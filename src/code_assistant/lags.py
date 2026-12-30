"""Features from earlier target values for ``kit``: the last known value, the same weekday, moving averages.

A prediction for the last day of the test period cannot know the days just before it. So every feature uses only
values that are at least ``horizon`` steps old, in the training rows, in the validation folds and in the test table
alike. The features of a row therefore never depend on the fold, and none of them holds an answer that would be
unknown on the day of the prediction.
"""

import itertools

import numpy as np
import pandas as pd

from src.code_assistant import columns

WITHOUT = "tanpa_lag"           # "ridge+tanpa_lag" is the same model without these features
MAX_CELLS = 30_000_000          # times x series that are kept in memory
MIN_HISTORY = 0.4               # a feature must be known for this share of the training rows
MAX_CANDIDATES = 10
_HOUR, _DAY = 3600, 86400


class Clock:
    """Turns the time column into whole steps (hours, days, weeks, months or the steps of a number column)."""

    def __init__(self, values):
        self.dated = columns.is_date(values)
        self.dayfirst = columns.day_first(values) if self.dated else None
        times = pd.Series(np.sort(self._read(values).dropna().unique()))
        if len(times) < 3:
            raise ValueError(f"Kolom waktu '{values.name}' punya kurang dari tiga waktu yang berbeda.")
        self.name, self.size, self.season, self.windows, self.year = "langkah", 1.0, None, (3, 10), None
        if not self.dated:
            gaps = times.diff().dropna()
            whole = bool(np.isclose(times % 1, 0).all())
            self.size = float(np.gcd.reduce(gaps.astype(np.int64))) if whole else float(gaps.min())
            self.start = float(times.iloc[0])
            return
        self.start = times.iloc[0].normalize()
        clock = (times - times.dt.normalize()).dt.total_seconds()
        if clock.nunique() == 1 and (times.dt.day.nunique() == 1 or times.dt.is_month_end.all()):
            self.name, self.season, self.windows = "bulan", 12, (3, 12)
            return
        seconds = times.diff().dropna().dt.total_seconds().round().astype(np.int64)
        step = int(np.gcd.reduce(seconds))
        if step >= _DAY and step % _DAY == 0:
            days = step // _DAY
            self.name, self.size = ("hari", _DAY) if days % 7 else ("minggu", 7 * _DAY)
            if self.name == "hari":
                self.season, self.windows, self.year = 7, (7, 28), 364
            else:
                self.season, self.windows = 52, (4, 12)
        elif step >= _HOUR and step % _HOUR == 0:
            self.name, self.size, self.season, self.windows, self.year = "jam", _HOUR, 24, (24, 168), 168
        else:                   # moments of single events: one value per day
            self.name, self.size, self.season, self.windows, self.year = "hari", _DAY, 7, (7, 28), 364

    def _read(self, values):
        return columns.parse_dates(values, self.dayfirst) if self.dated else pd.to_numeric(values, errors="coerce")

    def steps(self, values):
        times = self._read(values)
        if self.name == "bulan":
            return ((times.dt.year - self.start.year) * 12 + times.dt.month - self.start.month).to_numpy(dtype=float)
        if self.dated:
            return np.floor((times - self.start).dt.total_seconds().to_numpy(dtype=float) / self.size)
        return np.round((times.to_numpy(dtype=float) - self.start) / self.size)


def find_series(frame, time_column, skip):
    """The fewest columns that, together with the time, name one row: for example ["store", "item"].

    [] when every time occurs once, None when no such columns exist."""
    times = frame[time_column]
    if not times.duplicated().any():
        return []
    moments = times.nunique()
    options = []
    for column in frame.columns:
        values = frame[column]
        if column == time_column or column in skip or pd.api.types.is_float_dtype(values) or columns.is_date(values):
            continue
        different = values.nunique()
        if 2 <= different <= len(frame) / 3 and values.notna().all():
            options.append((different, column))
    options = [column for _, column in sorted(options, key=lambda o: -o[0])[:MAX_CANDIDATES]]
    some = times.drop_duplicates().sample(min(10, moments), random_state=0)
    part = frame[times.isin(some)]
    for size in (1, 2, 3):
        found = []
        for names in map(list, itertools.combinations(options, size)):
            if part.duplicated([time_column, *names]).any():
                continue
            count = len(frame[names].drop_duplicates())
            # A column that merely differs from row to row does not name a series that comes back.
            if len(frame) / count >= max(3, 0.1 * moments) and not frame.duplicated([time_column, *names]).any():
                found.append((count, names))
        if found:
            return min(found, key=lambda f: f[0])[1]
    return None


class PastValues:
    """Learned from the training table; ``numbers`` gives the features of any table with the same columns."""

    def __init__(self, train, answers, time_column, series, horizon=None, test=None, folds=5):
        self.time_column, self.series = time_column, list(series)
        self.clock = Clock(train[time_column])
        steps = self.clock.steps(train[time_column]).astype(np.int64)
        self.last = int(steps.max())
        self.assumed = False
        if horizon is None and test is not None:
            horizon = int(np.nanmax(self.clock.steps(test[time_column]))) - self.last
        elif horizon is None:           # as far ahead as a validation fold reaches
            horizon, self.assumed = int(np.ceil((self.last + 1) / (folds + 1))), True
        self.horizon = max(1, int(horizon))
        keys = self._keys(train)
        self.known = pd.Index(keys.unique())
        shape = (self.last + 1, len(self.known))
        if shape[0] * shape[1] > MAX_CELLS:
            raise ValueError(f"Terlalu besar untuk fitur waktu sebelumnya: {shape[0]} {self.clock.name} x {shape[1]} deret.")
        cells = pd.Series(np.asarray(answers, dtype=float)).groupby([steps, self.known.get_indexer(keys)]).mean()
        self.values = np.full(shape, np.nan)
        self.values[cells.index.get_level_values(0), cells.index.get_level_values(1)] = cells.to_numpy()
        seen = ~np.isnan(self.values)
        zero = np.zeros((1, shape[1]))
        self.count = np.vstack([zero, seen.cumsum(axis=0)])
        first = np.argmax(seen, axis=0)                 # small numbers keep the running sums exact
        self.centre = np.nan_to_num(self.values[first, np.arange(shape[1])])
        moved = np.where(seen, self.values - self.centre, 0.0)
        self.total = np.vstack([zero, moved.cumsum(axis=0)])
        self.squares = np.vstack([zero, (moved ** 2).cumsum(axis=0)])
        self.latest = np.maximum.accumulate(np.where(seen, np.arange(shape[0])[:, None], -1), axis=0)
        self.names = None
        made = self._all(train)
        self.names = [c for c in made if made[c].notna().mean() >= MIN_HISTORY and made[c].nunique() > 1]

    def _keys(self, frame):
        if not self.series:
            return pd.Series("", index=frame.index)
        return pd.Series(list(map("\x1f".join, zip(*(self._text(frame[c]) for c in self.series)))), index=frame.index)

    @staticmethod
    def _text(values):
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            values = values.astype(float)           # 3 and 3.0 are the same store
        return values.astype(str)

    def _at(self, step, series):
        """The value at a step; missing before the start, after the last known step, and for a new series."""
        usable = (step >= 0) & (step <= self.last) & (series >= 0)
        found = np.full(len(step), np.nan)
        found[usable] = self.values[step[usable], series[usable]]
        return found

    def _window(self, end, series, width):
        """(mean, standard deviation) of the ``width`` steps up to and including ``end``."""
        top = np.clip(end + 1, 0, self.last + 1)
        low = np.clip(end + 1 - width, 0, self.last + 1)
        column = np.maximum(series, 0)
        count = self.count[top, column] - self.count[low, column]
        count = np.where((series >= 0) & (count > 0), count, np.nan)
        mean = (self.total[top, column] - self.total[low, column]) / count
        square = (self.squares[top, column] - self.squares[low, column]) / count
        return mean + self.centre[column], np.sqrt(np.maximum(square - mean ** 2, 0))

    def _all(self, frame):
        steps = self.clock.steps(frame[self.time_column])
        steps = np.where(np.isnan(steps), -1, steps).astype(np.int64)
        series = self.known.get_indexer(self._keys(frame))
        end = steps - self.horizon                      # the last step that is known on the day of the prediction
        clock, made = self.clock, {}
        column = np.maximum(series, 0)
        latest = np.where((end >= 0) & (series >= 0), self.latest[np.clip(end, 0, self.last), column], -1)
        made["terakhir"] = self._at(latest, np.where(latest >= 0, series, -1))
        if clock.season:
            first = -(-self.horizon // clock.season) * clock.season
            seasons = [self._at(steps - first - k * clock.season, series) for k in range(4)]
            made[f"{first}_{clock.name}_lalu"] = seasons[0]
            made[f"{first + clock.season}_{clock.name}_lalu"] = seasons[1]
            known = ~np.isnan(np.array(seasons))
            made["rerata_musim"] = np.where(known.any(axis=0), np.nansum(seasons, axis=0) / np.maximum(known.sum(axis=0), 1), np.nan)
            if clock.year:
                far = -(-self.horizon // clock.year) * clock.year
                made[f"{far}_{clock.name}_lalu"] = self._at(steps - far, series)
        for width in clock.windows:
            made[f"rerata_{width}_{clock.name}"], spread = self._window(end, series, width)
        made[f"sebaran_{clock.windows[-1]}_{clock.name}"] = spread
        made["rerata_semua"] = self._window(end, series, self.last + 1)[0]
        return pd.DataFrame({f"lalu__{name}": values for name, values in made.items()}, index=frame.index)

    def numbers(self, frame):
        missing = [c for c in [self.time_column, *self.series] if c not in frame.columns]
        if missing:
            raise ValueError(f"Tabel ini tidak punya kolom {missing} yang dipakai untuk fitur waktu sebelumnya.")
        return self._all(frame)[self.names]

    def describe(self):
        return {"horizon": self.horizon, "unit": self.clock.name, "series": self.series, "features": self.names}
