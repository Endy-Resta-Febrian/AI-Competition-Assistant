"""Read-only CSV data tools for the agent.

Registered by ``register_data_tools(registry)`` (the assistant calls it after
``create_default_tool_registry``). The tools only read CSV files inside the
registry's allowed roots, in chunks, and never write anything. They look at
the first ``max_rows`` rows (default 200000), so a big file is not loaded whole;
every answer says how many rows were read and whether the file was cut.

Tools:
  csv_missing_report   columns with missing values (count and percent)
  csv_column_summary   one column: type, missing, top values or numeric statistics
  csv_group_mean       mean of a numeric column per group of another column
"""

import pandas as pd

from src.agent.tools import ToolDefinition, _resolve_allowed_path
from src.dataset.csv_reader import detect_delimiter

DATA_TOOL_NAMES = ("csv_missing_report", "csv_column_summary", "csv_group_mean")

DEFAULT_MAX_ROWS = 200_000
HARD_MAX_ROWS = 1_000_000
CHUNK_ROWS = 50_000
MAX_MISSING_LISTED = 40
TOP_VALUES = 15
MAX_GROUPS = 30


def _clamp_rows(max_rows):
    if max_rows is None:
        return DEFAULT_MAX_ROWS
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer.")
    return min(max_rows, HARD_MAX_ROWS)


def _csv_path(path, roots):
    resolved = _resolve_allowed_path(path, roots)
    if not resolved.is_file() or resolved.suffix.lower() != ".csv":
        raise ValueError("path must be a CSV file.")
    return resolved


def _read(path, max_rows, usecols=None):
    """Read up to max_rows rows in chunks. Returns (list_of_chunks, truncated).

    The file is always closed before returning (needed on Windows).
    """
    chunks = []
    read = 0
    truncated = False
    with pd.read_csv(path, chunksize=CHUNK_ROWS, usecols=usecols, sep=detect_delimiter(path),
                     encoding="utf-8-sig") as reader:
        for chunk in reader:
            room = max_rows - read
            if room <= 0:
                truncated = True
                break
            if len(chunk) > room:
                chunks.append(chunk.iloc[:room])
                truncated = True
                break
            chunks.append(chunk)
            read += len(chunk)
    return chunks, truncated


def _header(path):
    return list(pd.read_csv(path, nrows=0, sep=detect_delimiter(path), encoding="utf-8-sig").columns)


def _need_column(columns, name):
    if name not in columns:
        shown = ", ".join(columns[:60])
        raise ValueError(f"Column {name!r} not found. Columns: {shown}")


def register_data_tools(registry):
    """Add the read-only CSV data tools to ``registry``."""
    roots = registry.allowed_roots

    def csv_missing_report_tool(path, max_rows=None):
        resolved = _csv_path(path, roots)
        limit = _clamp_rows(max_rows)
        columns = _header(resolved)
        missing = pd.Series(0, index=columns, dtype="int64")
        rows = 0
        chunks, truncated = _read(resolved, limit)
        for chunk in chunks:
            missing = missing.add(chunk.isna().sum(), fill_value=0)
            rows += len(chunk)
        missing = missing[missing > 0].sort_values(ascending=False)
        listed = [
            {"column": name, "missing": int(count), "percent": round(count / rows * 100, 2)}
            for name, count in missing.head(MAX_MISSING_LISTED).items()
        ] if rows else []
        return {
            "file": resolved.name,
            "rows_read": rows,
            "file_truncated_at_max_rows": truncated,
            "columns": len(columns),
            "columns_with_missing": int(len(missing)),
            "top_columns_with_missing": listed,
            "note": "Counts cover only the rows read." if truncated else "Counts cover the whole file.",
        }

    def csv_column_summary_tool(path, column, max_rows=None):
        resolved = _csv_path(path, roots)
        limit = _clamp_rows(max_rows)
        _need_column(_header(resolved), column)
        chunks, truncated = _read(resolved, limit, usecols=[column])
        series = pd.concat([c[column] for c in chunks], ignore_index=True) if chunks else pd.Series([], dtype="object")
        rows = len(series)
        result = {
            "file": resolved.name,
            "column": column,
            "rows_read": rows,
            "file_truncated_at_max_rows": truncated,
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_percent": round(float(series.isna().mean() * 100), 2) if rows else 0.0,
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series) and result["unique"] > 15:
            described = series.describe()
            result["statistics"] = {
                key: round(float(described[key]), 4)
                for key in ("mean", "std", "min", "25%", "50%", "75%", "max") if key in described
            }
        else:
            counts = series.value_counts(dropna=True).head(TOP_VALUES)
            result["top_values"] = [
                {"value": str(value), "count": int(count), "percent": round(count / rows * 100, 2)}
                for value, count in counts.items()
            ]
        return result

    def csv_group_mean_tool(path, group_column, value_column, max_rows=None):
        resolved = _csv_path(path, roots)
        limit = _clamp_rows(max_rows)
        columns = _header(resolved)
        _need_column(columns, group_column)
        _need_column(columns, value_column)
        if group_column == value_column:
            raise ValueError("group_column and value_column must differ.")
        chunks, truncated = _read(resolved, limit, usecols=[group_column, value_column])
        data = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=[group_column, value_column])
        values = pd.to_numeric(data[value_column], errors="coerce")
        if values.notna().sum() == 0:
            raise ValueError(f"Column {value_column!r} is not numeric.")
        grouped = values.groupby(data[group_column]).agg(["count", "mean"]).sort_values("count", ascending=False)
        listed = [
            {"group": str(name), "rows": int(row["count"]), "mean": round(float(row["mean"]), 4)}
            for name, row in grouped.head(MAX_GROUPS).iterrows()
        ]
        return {
            "file": resolved.name,
            "group_column": group_column,
            "value_column": value_column,
            "rows_read": int(len(data)),
            "file_truncated_at_max_rows": truncated,
            "groups": int(len(grouped)),
            "groups_listed": listed,
            "overall_mean": round(float(values.mean()), 4),
        }

    path_schema = {"type": "string", "minLength": 1, "maxLength": 4096,
                   "description": "CSV path inside an allowed filesystem root."}
    column_schema = {"type": "string", "minLength": 1, "maxLength": 256}
    rows_schema = {"type": "integer",
                   "description": f"Rows to read from the start (default {DEFAULT_MAX_ROWS}, max {HARD_MAX_ROWS})."}

    def add(definition):
        if definition.name not in registry.names:  # never clash with another tool of the same name
            registry.register(definition)

    add(ToolDefinition(
        name="csv_missing_report",
        description=(
            "List the columns of a CSV that have missing values, with counts "
            "and percent. Reads the first rows in chunks. Read-only."),
        parameters={"type": "object",
                    "properties": {"path": path_schema, "max_rows": rows_schema},
                    "required": ["path"], "additionalProperties": False},
        handler=csv_missing_report_tool,
        read_only=True,
    ))
    add(ToolDefinition(
        name="csv_column_summary",
        description=(
            "Summarize one CSV column: type, missing values, unique count, and "
            "either the most frequent values (categories, class labels) or "
            "numeric statistics. Read-only."),
        parameters={"type": "object",
                    "properties": {"path": path_schema, "column": column_schema, "max_rows": rows_schema},
                    "required": ["path", "column"], "additionalProperties": False},
        handler=csv_column_summary_tool,
        read_only=True,
    ))
    add(ToolDefinition(
        name="csv_group_mean",
        description=(
            "Mean of a numeric CSV column for each value of another column "
            "(for example the mean distance per class label). Read-only."),
        parameters={"type": "object",
                    "properties": {"path": path_schema, "group_column": column_schema,
                                   "value_column": column_schema, "max_rows": rows_schema},
                    "required": ["path", "group_column", "value_column"],
                    "additionalProperties": False},
        handler=csv_group_mean_tool,
        read_only=True,
    ))
    return registry
