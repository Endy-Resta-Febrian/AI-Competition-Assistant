from importlib.util import find_spec
import csv
from pathlib import Path

import pandas as pd


SUPPORTED_EXTENSIONS = {
    ".csv", ".xlsx", ".xls", ".parquet",
    ".png", ".jpg", ".jpeg", ".webp",
    ".wav", ".mp3", ".flac"
}

TABULAR_EXTENSIONS = {
    ".csv", ".xlsx", ".xls", ".parquet"
}


def inspect_csv(file_path):
    path = Path(file_path)

    if path.is_dir():
        raise IsADirectoryError(
            f"Expected a CSV file, got a directory: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.suffix.lower() != ".csv":
        raise ValueError("This inspector currently supports CSV files only.")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        sample = file.read(8192)
        file.seek(0)

        if not sample.strip():
            raise ValueError("CSV file is empty.")

        try:
            dialect = csv.Sniffer().sniff(
                sample, delimiters=",;\t|"
            )
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(file, dialect=dialect)
        columns = reader.fieldnames or []
        row_count = sum(1 for _ in reader)

    return {
        "file": str(path.resolve()),
        "rows": row_count,
        "columns": len(columns),
        "column_names": columns,
        "size_bytes": path.stat().st_size
    }


def inspect_tabular(file_path):
    path = Path(file_path)

    if path.is_dir():
        raise IsADirectoryError(
            f"Expected a tabular file, got a directory: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    extension = path.suffix.lower()

    if extension not in TABULAR_EXTENSIONS:
        raise ValueError(
            f"Unsupported tabular extension: {extension}. "
            f"Supported formats: {sorted(TABULAR_EXTENSIONS)}"
        )

    if extension == ".csv":
        return inspect_csv(path)

    if extension == ".xlsx":
        if find_spec("openpyxl") is None:
            raise ImportError(
                "Reading XLSX requires optional 'openpyxl'. "
                "Install with: pip install openpyxl"
            )
        dataframe = pd.read_excel(path, engine="openpyxl")

    elif extension == ".xls":
        if find_spec("xlrd") is None:
            raise ImportError(
                "Reading XLS requires optional 'xlrd'. "
                "Install with: pip install xlrd"
            )
        dataframe = pd.read_excel(path, engine="xlrd")

    else:
        if find_spec("pyarrow") is not None:
            engine = "pyarrow"
        elif find_spec("fastparquet") is not None:
            engine = "fastparquet"
        else:
            raise ImportError(
                "Reading Parquet requires an optional engine. "
                "Install one with: pip install pyarrow"
            )

        dataframe = pd.read_parquet(path, engine=engine)

    return {
        "file": str(path.resolve()),
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "column_names": [str(column) for column in dataframe.columns],
        "size_bytes": path.stat().st_size
    }


def inspect_directory(directory_path, recursive=False):
    path = Path(directory_path)

    if not path.is_dir():
        raise NotADirectoryError(path)

    if not isinstance(recursive, bool):
        raise TypeError("recursive must be a boolean.")

    counts = {ext: 0 for ext in sorted(SUPPORTED_EXTENSIONS)}
    total = 0

    items = path.rglob("*") if recursive else path.iterdir()

    for item in items:
        if item.is_symlink():
            continue

        if item.is_file() and item.suffix.lower() in counts:
            counts[item.suffix.lower()] += 1
            total += 1

    return {
        "directory": str(path.resolve()),
        "total_supported_files": total,
        "files_by_extension": {
            ext: count for ext, count in counts.items() if count
        },
        "recursive": recursive
    }
