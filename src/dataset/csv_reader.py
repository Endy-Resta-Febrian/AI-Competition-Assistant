"""Read a CSV for analysis without guessing wrong about separators and codes."""

import csv
import hashlib
import os
import re
from itertools import islice
from pathlib import Path

import pandas as pd

ENCODING = "utf-8-sig"
OTHER_DELIMITERS = (";", "\t", "|")
SAMPLE_ROWS = 50


def _column_count(path, delimiter):
    """Columns per row when every sampled row agrees, otherwise 0."""
    try:
        with Path(path).open("r", encoding=ENCODING, newline="") as file:
            rows = islice(csv.reader(file, delimiter=delimiter), SAMPLE_ROWS)
            counts = {len(row) for row in rows if row}
    except csv.Error:
        return 0
    return counts.pop() if len(counts) == 1 else 0


def detect_delimiter(path):
    """Comma, unless only another separator splits the file into columns."""
    if _column_count(path, ",") > 1:
        return ","
    best = max(OTHER_DELIMITERS, key=lambda item: _column_count(path, item))
    return best if _column_count(path, best) > 1 else ","


def _is_code(series):
    """Whole digits where at least one value starts with a zero, such as 0601."""
    values = series.dropna().str.strip()
    return bool(
        len(values)
        and values.str.fullmatch(r"\d+").all()
        and values.str.match(r"0\d").any()
    )


def read_dataset_csv(path, numeric_columns=()):
    """(dataframe, delimiter, code columns kept as text).

    A number column written with leading zeros is a code: as a number, 0601
    becomes 601 and gets a meaningless mean. ``numeric_columns`` stay numbers.
    """
    delimiter = detect_delimiter(path)
    options = {"sep": delimiter, "encoding": ENCODING, "low_memory": False}
    dataframe = pd.read_csv(path, **options)

    candidates = [
        column for column in dataframe.select_dtypes(include="number").columns
        if column not in numeric_columns
        and (dataframe[column].dropna() % 1 == 0).all()
    ]
    if not candidates:
        return dataframe, delimiter, []

    as_text = pd.read_csv(
        path, dtype={column: str for column in candidates}, **options
    )
    codes = [column for column in candidates if _is_code(as_text[column])]
    for column in codes:
        dataframe[column] = as_text[column]
    return dataframe, delimiter, codes


def report_prefix(path):
    """A report name that differs for two files with the same name.

    The folder makes it readable; the hash of the full path makes it unique.
    """
    resolved = Path(path).expanduser().resolve()
    digest = hashlib.sha256(
        os.path.normcase(str(resolved)).encode("utf-8")
    ).hexdigest()[:8]
    name = f"{resolved.parent.name}_{resolved.stem}".strip("_")
    name = re.sub(r"[^\w.-]+", "_", name)[-60:]
    return f"{name}_{digest}"
