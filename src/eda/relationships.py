"""Duplicate rows, and how strongly each feature separates the classes."""

import math

import numpy as np
import pandas as pd

MAX_DISCRETE_VALUES = 10
MAX_UNIQUE_SHARE = 0.5


def is_discrete(series):
    """Categories, or numbers with only a few different values."""
    return (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or series.nunique() <= MAX_DISCRETE_VALUES
    )


def is_mostly_unique(series):
    """Text that hardly repeats, such as an ID or a free-text note."""
    values = series.dropna()
    return (
        not pd.api.types.is_numeric_dtype(series)
        and values.nunique() > max(
            MAX_DISCRETE_VALUES, MAX_UNIQUE_SHARE * len(values)
        )
    )


def _is_row_identifier(series):
    return series.is_unique and not pd.api.types.is_float_dtype(series)


def analyze_duplicates(dataframe):
    """Rows repeated exactly, and rows repeated apart from their identifier.

    An identifier is different on every row, so it hides repeated content.
    """
    def count(frame):
        repeated = int(frame.duplicated().sum())
        return {
            "count": repeated,
            "percentage": round(repeated / len(frame) * 100, 2),
        }

    identifiers = [
        column for column in dataframe.columns
        if _is_row_identifier(dataframe[column])
    ]
    content = dataframe.drop(columns=identifiers)
    return {
        "exact": count(dataframe),
        "identifier_columns": [str(column) for column in identifiers],
        "ignoring_identifiers": (
            count(content) if identifiers and content.shape[1] else None
        ),
    }


def _cramers_v(feature, target):
    """Bias-corrected, so a feature with many categories is not favoured."""
    table = pd.crosstab(feature, target).to_numpy(dtype=float)
    total = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    phi2 = ((table - expected) ** 2 / expected).sum() / total
    rows, columns = table.shape
    phi2 = max(0.0, phi2 - (rows - 1) * (columns - 1) / (total - 1))
    rows -= (rows - 1) ** 2 / (total - 1)
    columns -= (columns - 1) ** 2 / (total - 1)
    smallest = min(rows, columns) - 1
    return min(1.0, math.sqrt(phi2 / smallest)) if smallest > 0 else None


def _correlation_ratio(feature, target):
    """Eta: the part of the spread of a number that lies between classes."""
    groups = feature.astype(float).groupby(target.to_numpy())
    overall = feature.mean()
    between = (groups.count() * (groups.mean() - overall) ** 2).sum()
    spread = ((feature - overall) ** 2).sum()
    return min(1.0, math.sqrt(between / spread)) if spread > 0 else None


def analyze_class_relationships(dataframe, target):
    """Per feature a strength from 0 to 1, strongest first."""
    results = {}
    for column in dataframe.columns:
        if column == target:
            continue

        feature = dataframe[column]
        if pd.api.types.is_float_dtype(feature):
            feature = feature.replace([np.inf, -np.inf], np.nan)
        paired = feature.notna() & dataframe[target].notna()
        feature, classes = feature[paired], dataframe.loc[paired, target]

        method = strength = warning = None
        if feature.nunique() < 2 or classes.nunique() < 2:
            warning = "Kolom konstan atau kosong."
        elif is_mostly_unique(feature):
            warning = "Hampir semua nilai unik (ID atau teks bebas)."
        elif is_discrete(feature):
            method, strength = "cramers_v", _cramers_v(feature, classes)
        else:
            method = "correlation_ratio"
            strength = _correlation_ratio(feature, classes)

        results[str(column)] = {
            "method": method,
            "strength": None if strength is None else float(strength),
            "sample_size": int(paired.sum()),
            "warning": warning,
        }

    return dict(sorted(
        results.items(), key=lambda item: -(item[1]["strength"] or 0)
    ))
