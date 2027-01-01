"""Summaries of an extra table as they were known at the moment of each row of train and test.

A customer who leaves in March may not be described by a purchase in May. So
every row gets a summary of the rows with its key that are strictly earlier.
All of them are running values over the sorted table, and a row of train looks
up the last one before its own moment: no work is repeated for a key that
occurs in many rows.
"""

import numpy as np
import pandas as pd

from src.code_assistant import columns

ENOUGH = 0.05           # with fewer earlier rows, the date in train is a start, such as a day of registration
SOME = 0.01             # with fewer later rows there is nothing to leave out


def moments(here, there, day_first=(True, True)):
    """Two comparable arrays of numbers for a time column of train or test and one of the extra table; NaN is unknown.

    A table with whole days only says nothing about the hour, so the other one is then read as whole days too.
    ``day_first`` says it for the two columns, see ``columns.day_first``. Returns also how many of these numbers are
    one day, or 1 for a column of numbers.
    """
    if pd.api.types.is_numeric_dtype(here) and pd.api.types.is_numeric_dtype(there):
        return here.to_numpy(dtype=float, na_value=np.nan), there.to_numpy(dtype=float, na_value=np.nan), 1
    read = [columns.parse_dates(values, first) for values, first in zip((here, there), day_first)]
    if (read[1].dropna() == read[1].dropna().dt.normalize()).all():
        read[0] = read[0].dt.normalize()
    start = pd.Timestamp("2000-01-01")
    return *((dates - start).dt.total_seconds().to_numpy(dtype=float) for dates in read), 86400


class Before:
    """Where every row of a table stands in the rows of the extra table with the same key, sorted by time."""

    def __init__(self, codes, times, rows, row_times):
        known = np.flatnonzero((rows >= 0) & ~np.isnan(row_times))
        self.order = known[np.lexsort((row_times[known], rows[known]))]
        self.rows = rows[self.order]
        moments_known, place = np.unique(row_times[self.order], return_inverse=True)
        steps = len(moments_known) + 1
        asked = (codes >= 0) & ~np.isnan(times)
        wanted = np.where(asked, codes, 0) * steps + np.searchsorted(moments_known, np.where(asked, times, 0), "left")
        self.last = np.searchsorted(self.rows * steps + place, wanted, "left") - 1      # the last earlier row
        self.first = np.searchsorted(self.rows, codes, "left")
        self.total = np.where(asked, np.searchsorted(self.rows, codes, "right") - self.first, 0)
        self.count = np.where(asked, self.last - self.first + 1, 0)
        self.last = np.where(self.count > 0, self.last, -1)

    def at(self, running):
        """The running values at the last earlier row; missing where there is none."""
        return pd.Series(np.asarray(running)).reindex(self.last).to_numpy()     # -1 is not a row


def later_share(before):
    """(share of the rows that come earlier, share that does not), over all rows with a known time."""
    total = before.total.sum()
    earlier = before.count.sum() / total if total else 0.0
    return earlier, (1 - earlier) if total else 0.0


def summarise(table, plan, before, times, row_times, unit, order):
    """One row per row of train or test: the columns of ``tables._summarise``, over earlier rows only."""
    rows = before.rows
    table = table.iloc[before.order].reset_index(drop=True)
    steps = row_times[before.order]

    def per_key(values):
        return pd.Series(np.asarray(values)).groupby(rows)

    def different(values):
        """Running number of different values."""
        new = ~pd.DataFrame({"key": rows, "value": values}).duplicated() & values.notna()
        return per_key(new.astype(float)).cumsum()

    made = {"baris": before.count.astype(float)}
    unit_name = "hari_" if unit > 1 else ""
    made[f"{order}__{unit_name}sejak_terakhir"] = (times - before.at(steps)) / unit
    for column, (kind, details) in plan["columns"].items():
        values = table[column]
        if kind == "id":
            made[f"{column}__beda"] = before.at(different(values))
        elif kind == "date":
            days = (columns.parse_dates(values, details[0]) - pd.Timestamp("2000-01-01")).dt.total_seconds() / 86400
            first = before.at(per_key(per_key(days.fillna(np.inf)).cummin()).ffill())
            last = before.at(per_key(days.fillna(-np.inf)).cummax())
            first, last = (np.where(np.isfinite(found), found, np.nan) for found in (first, last))
            if unit > 1:        # relative to the row itself: absolute days would only tell train and test apart
                made[f"{column}__hari_sejak_pertama"] = times / unit - first
                if column != order:
                    made[f"{column}__hari_sejak_terakhir"] = times / unit - last
            made[f"{column}__rentang_hari"] = last - first
        elif kind == "number":
            made |= {f"{column}__{name}": found for name, found in _number(values, before, per_key, plan["few"]).items()}
        else:
            text = values.astype(str).where(values.notna())
            made[f"{column}__beda"] = before.at(different(text))
            made[f"{column}__tersering"] = _most_frequent(text, rows, before, per_key)
            known = before.at(per_key(text.notna().astype(float)).cumsum())
            for level in details:
                hits = before.at(per_key((text == level).astype(float)).cumsum())
                made[f"{column}__bagian_{level[:30]}"] = np.divide(hits, known, out=np.full(len(hits), np.nan), where=known > 0)
    return pd.DataFrame(made)


def _number(values, before, per_key, few):
    values = values.astype(float).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    centre = per_key(values).transform("first").fillna(0.0)     # only for the precision of the sums; it drops out again
    moved = (values - centre).fillna(0.0)
    count = before.at(per_key(values.notna().astype(float)).cumsum())
    some = np.where(count > 0, count, np.nan)
    total, centre = before.at(per_key(moved).cumsum()), before.at(centre)
    stats = {"rerata": centre + total / some,
             "maks": before.at(per_key(values.fillna(-np.inf)).cummax())}
    if not few:
        squares = before.at(per_key(moved ** 2).cumsum())
        spread = np.maximum(squares - total ** 2 / some, 0)
        stats |= {"jumlah": centre * some + total, "min": before.at(per_key(values.fillna(np.inf)).cummin()),
                  "sebaran": np.sqrt(spread / np.where(some > 1, some - 1, np.nan)),
                  "terakhir": before.at(per_key(values).ffill())}
    return {name: np.where(np.isfinite(found), found, np.nan) for name, found in stats.items()}


def _most_frequent(text, rows, before, per_key):
    """The most frequent value so far; of two equally frequent ones the first in the alphabet."""
    codes, levels = pd.factorize(text, sort=True)
    if not len(levels):
        return np.full(len(before.last), np.nan, dtype=object)
    times_seen = pd.DataFrame({"key": rows, "value": codes}).groupby(["key", "value"]).cumcount() + 1
    rank = np.where(codes >= 0, times_seen * len(levels) + len(levels) - 1 - codes, 0)
    best = before.at(per_key(rank).cummax())
    found = np.full(len(best), np.nan, dtype=object)
    known = np.nan_to_num(best) > 0
    found[known] = np.asarray(levels, dtype=object)[len(levels) - 1 - (best[known].astype(np.int64) % len(levels))]
    return found
