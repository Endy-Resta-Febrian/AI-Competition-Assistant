"""Choose the feature columns of a table when nobody declared their roles."""

import pandas as pd

from src.dataset.leakage import find_target_copies
from src.dataset.schema_profiler import UniversalSchemaProfiler

MAX_CATEGORIES = 50
MIN_ROWS = 20


def _counts_rows(values):
    """1, 2, 3, ...: a row number, not a measurement."""
    return (
        len(values) >= MIN_ROWS
        and values.notna().all()
        and bool((values.diff().dropna() == 1).all())
    )


def _role(profiler, column, values):
    """(role, None), or (None, why the column is left out)."""
    different = values.nunique()
    if different == 0:
        return None, "kosong"
    if different == 1:
        return None, "isinya hanya satu nilai"

    role = profiler._infer_role(column, values)[0]
    if role == "identifier":
        # A shop or region code that repeats is a category, not a row ID.
        repeats = different <= MAX_CATEGORIES and different <= 0.5 * values.count()
        return ("categorical", None) if repeats else (None, "kolom ID")

    if (
        pd.api.types.is_numeric_dtype(values)
        and not pd.api.types.is_bool_dtype(values)
    ):
        if _counts_rows(values):
            return None, "nomor urut baris"
        return "numerical", None

    if role == "datetime":
        return None, "tanggal belum didukung di perintah ini"
    if different >= MIN_ROWS and different >= 0.98 * values.count():
        return None, "hampir semua nilainya berbeda"
    if role == "text" and different > MAX_CATEGORIES:
        return None, "teks bebas"
    return "categorical", None


def choose_features(dataframe, target, task_type):
    """(feature roles, {column left out: reason})."""
    profiler = UniversalSchemaProfiler(dataframe)
    copies = {
        item["column"]: item["reason"]
        for item in find_target_copies(dataframe, target, task_type)
        if item["level"] == "proven"
    }
    roles = {"numerical": [], "categorical": [], "ordinal": []}
    left_out = {}

    for column in dataframe.columns:
        if column == target:
            continue
        if column in copies:
            left_out[column] = f"membocorkan target. {copies[column]}"
            continue
        role, reason = _role(profiler, column, dataframe[column])
        if role is None:
            left_out[column] = reason
        else:
            roles[role].append(column)

    if not any(roles.values()):
        raise ValueError(
            "Tidak ada kolom yang bisa dipakai sebagai fitur: "
            + "; ".join(f"{name} ({why})" for name, why in left_out.items())
        )
    return roles, left_out
