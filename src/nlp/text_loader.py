import csv
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import pandas as pd

from src.dataset.schema_profiler import UniversalSchemaProfiler


@dataclass(frozen=True)
class TextDataset:
    dataframe: pd.DataFrame
    text_columns: list[str]
    target_column: str | None
    schema_profile: dict
    source_path: str


def _read_dataframe(path: Path, encoding: str) -> pd.DataFrame:
    extension = path.suffix.lower()

    if extension == ".csv":
        with path.open("r", encoding=encoding, newline="") as file:
            sample = file.read(8192)

        if not sample.strip():
            raise ValueError("CSV file is empty or has no header.")

        try:
            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|",
            )
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = ","

        try:
            return pd.read_csv(
                path,
                sep=delimiter,
                encoding=encoding,
            )
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "CSV file is empty or has no header."
            ) from exc

    if extension == ".xlsx":
        if find_spec("openpyxl") is None:
            raise ImportError(
                "Reading XLSX requires optional 'openpyxl'. "
                "Install with: pip install openpyxl"
            )
        return pd.read_excel(path, engine="openpyxl")

    if extension == ".xls":
        if find_spec("xlrd") is None:
            raise ImportError(
                "Reading XLS requires optional 'xlrd'. "
                "Install with: pip install xlrd"
            )
        return pd.read_excel(path, engine="xlrd")

    if extension == ".parquet":
        if find_spec("pyarrow") is not None:
            engine = "pyarrow"
        elif find_spec("fastparquet") is not None:
            engine = "fastparquet"
        else:
            raise ImportError(
                "Reading Parquet requires an optional engine. "
                "Install one with: pip install pyarrow"
            )
        return pd.read_parquet(path, engine=engine)

    raise ValueError(
        f"Unsupported file extension: {extension}. "
        "Supported formats: .csv, .xlsx, .xls, .parquet"
    )

def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input dataset must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Dataset must not be empty.")

    if dataframe.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    if not all(
        isinstance(column, str) and column.strip()
        for column in dataframe.columns
    ):
        raise ValueError("All column names must be non-empty strings.")


def load_text_dataset(
    file_path,
    text_columns=None,
    target_column=None,
    declared_roles=None,
    encoding="utf-8-sig",
) -> TextDataset:
    """
    Load a tabular dataset and identify its text columns.

    Automatic text detection uses UniversalSchemaProfiler.
    Explicit text_columns can be used for short text fields
    that are not automatically classified as free text.
    """
    path = Path(file_path)

    if path.is_dir():
        raise IsADirectoryError(
            f"Expected a dataset file, got a directory: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    if not isinstance(encoding, str) or not encoding.strip():
        raise ValueError("encoding must be a non-empty string.")

    dataframe = _read_dataframe(path, encoding)
    _validate_dataframe(dataframe)

    if target_column is not None:
        if (
            not isinstance(target_column, str)
            or target_column not in dataframe.columns
        ):
            raise ValueError(
                f"Target column '{target_column}' does not exist."
            )

    if declared_roles is None:
        declared_roles = {}
    elif not isinstance(declared_roles, dict):
        raise TypeError("declared_roles must be a dictionary.")

    roles = dict(declared_roles)

    if text_columns is not None:
        if isinstance(text_columns, str):
            text_columns = [text_columns]
        elif not isinstance(text_columns, (list, tuple)):
            raise TypeError(
                "text_columns must be a string, list, tuple, or None."
            )

        if not text_columns:
            raise ValueError("text_columns must not be empty.")

        if not all(
            isinstance(column, str) for column in text_columns
        ):
            raise TypeError("Every text column name must be a string.")

        if len(text_columns) != len(set(text_columns)):
            raise ValueError("text_columns contains duplicates.")

        missing_columns = set(text_columns) - set(dataframe.columns)
        if missing_columns:
            raise ValueError(
                f"Text columns do not exist: {sorted(missing_columns)}"
            )

        if target_column in text_columns:
            raise ValueError(
                "Target column cannot also be a text feature column."
            )

        for column in text_columns:
            if column in roles and roles[column] != "text":
                raise ValueError(
                    f"Column '{column}' already has a conflicting "
                    "declared role."
                )
            roles[column] = "text"

    if target_column in roles:
        roles.pop(target_column)

    schema_profile = UniversalSchemaProfiler(dataframe).profile(
        target_column=target_column,
        declared_roles=roles,
    )

    detected_text_columns = [
        item["column"]
        for item in schema_profile["columns"]
        if item["semantic_role"] == "text"
    ]

    for column in detected_text_columns:
        values = dataframe[column].dropna()
        if not all(isinstance(value, str) for value in values):
            raise TypeError(
                f"Text column '{column}' contains non-string values."
            )

    return TextDataset(
        dataframe=dataframe,
        text_columns=detected_text_columns,
        target_column=target_column,
        schema_profile=schema_profile,
        source_path=str(path.resolve()),
    )
