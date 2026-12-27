"""Dates and free text for ``kit``: recognise them and turn them into numbers, and split rows by time.

Dates need no training. Text features are learned, so ``TextFeatures`` is
fitted on the training rows of a fold only.
"""

import re

import numpy as np
import pandas as pd

TEXT_WORDS = 3              # nearly unique values with fewer words on average are codes, not text
TEXT_PARTS = 64             # numbers per text column
MEMORY_VALUES = 20_000_000  # text numbers of all folds together; large tables get fewer per column
_YEAR_FIRST = re.compile(r"^\d{4}[-/.]\d{1,2}([-/.]\d{1,2}([ T].*)?)?$")
_YEAR_LAST = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}([ T].*)?$")


# ---------------------------------------------------------------- dates
def _strings(values):
    return values.dropna().astype(str).str.strip()


def is_date(values):
    if pd.api.types.is_datetime64_any_dtype(values):
        return True
    if pd.api.types.is_numeric_dtype(values) or isinstance(values.dtype, pd.CategoricalDtype):
        return False
    found = _strings(values).drop_duplicates().head(200)
    if found.empty or not all(_YEAR_FIRST.match(v) or _YEAR_LAST.match(v) for v in found):
        return False
    return parse_dates(found, day_first(found)).notna().mean() >= 0.9


def day_first(values):
    """31/12/2024 or 12/31/2024? Learned from the training table; day first when the values fit both."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return True
    parts = _strings(values).drop_duplicates().str.extract(_YEAR_LAST)
    second = pd.to_numeric(parts[1], errors="coerce")
    return not (second > 12).any()


def parse_dates(values, dayfirst):
    """Timestamps without time zone; NaT for what is not a date."""
    if not pd.api.types.is_datetime64_any_dtype(values):
        text = values.where(values.isna(), values.astype(str).str.strip())
        # Only the 31/12/2024 form may be turned around: 2024-02-01 always has the month in the middle.
        unique = pd.Series(text.dropna().unique(), dtype=object)
        turned = unique.map(lambda v: bool(_YEAR_LAST.match(v))).astype(bool)
        read = pd.concat([
            pd.to_datetime(unique[turned], errors="coerce", format="mixed", dayfirst=dayfirst, utc=True),
            pd.to_datetime(unique[~turned], errors="coerce", format="mixed", utc=True)])
        values = pd.to_datetime(text.map(dict(zip(unique[read.index], read))), utc=True)
    elif values.dt.tz is not None:
        values = values.dt.tz_convert("UTC")
    return values.dt.tz_localize(None) if values.dt.tz is not None else values


class DateColumn:
    def __init__(self, name, values):
        self.name, self.dayfirst = name, day_first(values)
        dates = parse_dates(values, self.dayfirst)
        self.start = dates.min()
        made = self._all(dates)
        self.parts = [part for part in made.columns if made[part].nunique() > 1]

    def _all(self, dates):
        days = (dates - self.start).dt.total_seconds() / 86400
        parts = {"hari_ke": np.floor(days), "bulan": dates.dt.month, "tanggal": dates.dt.day,
                 "hari_minggu": dates.dt.day_of_week, "hari_tahun": dates.dt.day_of_year, "jam": dates.dt.hour}
        return pd.DataFrame({f"{self.name}__{part}": pd.Series(v, dtype=float) for part, v in parts.items()},
                            index=dates.index)

    def numbers(self, values):
        return self._all(parse_dates(values, self.dayfirst))[self.parts]


# ---------------------------------------------------------------- time order
def comes_after(train, test):
    """True when every date of the test table lies at or after the last date of the training table."""
    order = day_first(train)
    train, test = parse_dates(train, order), parse_dates(test, order)
    return bool(train.notna().any() and test.notna().any() and test.min() >= train.max() and test.max() > train.max())


def time_order(values):
    """Sortable numbers for a date or number column."""
    if is_date(values):
        values = parse_dates(values, day_first(values))
    elif not pd.api.types.is_numeric_dtype(values):
        raise ValueError(f"Kolom waktu '{values.name}' harus berisi tanggal (misalnya 2024-12-31) atau angka yang urut.")
    if values.isna().any():
        raise ValueError(f"Kolom waktu '{values.name}' punya {int(values.isna().sum())} nilai kosong atau bukan tanggal.")
    return values


def time_splits(values, folds, usable=lambda fitted_on, tested_on: True):
    """Train on the past, test on the block after it. Rows of the same moment stay together.

    Early folds that are not ``usable`` (for example one class only) are left out.
    """
    order = time_order(values)
    before = order.rank(method="min").to_numpy() - 1        # rows that are earlier
    block = np.floor(before * (folds + 1) / len(order)).astype(int)
    splits = [(np.flatnonzero(block < b), np.flatnonzero(block == b)) for b in np.unique(block)[1:]]
    splits = [split for split in splits if usable(*split)]
    if len(splits) < 2:
        raise ValueError(f"Data tidak bisa dibagi menurut waktu '{values.name}': terlalu sedikit waktu yang berbeda, "
                         "atau kelasnya tidak lengkap di awal data. Pakai time_column=False untuk pembagian acak.")
    return splits


# ---------------------------------------------------------------- text
def words(values):
    return values.astype("string").fillna("").str.split().str.len()


class TextFeatures:
    """TF-IDF of every text column, reduced to a few numbers. Learned from the rows given to ``fit``."""

    def __init__(self, folds, seed):
        self.folds, self.seed = folds, seed
        self.parts = {}

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        wanted = min(TEXT_PARTS, max(16, MEMORY_VALUES // (len(texts) * self.folds * texts.shape[1])))
        for column in texts.columns:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
            try:
                matrix = vectorizer.fit_transform(texts[column])
            except ValueError:              # no word appears twice
                continue
            size = min(wanted, matrix.shape[1] - 1, matrix.shape[0] - 1)
            if size < 1:
                continue
            reducer = TruncatedSVD(size, random_state=self.seed)
            scale = float(reducer.fit_transform(matrix).std()) or 1.0
            self.parts[column] = (vectorizer, reducer, scale)
        return self

    def transform(self, texts):
        made = [reducer.transform(vectorizer.transform(texts[column])) / scale
                for column, (vectorizer, reducer, scale) in self.parts.items()]
        # Rounded, because the last digits depend on the number of CPU threads and could change a tree.
        return np.hstack(made).round(5).astype(np.float32) if made else np.zeros((len(texts), 0), dtype=np.float32)
