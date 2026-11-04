import csv
from pathlib import Path

SUPPORTED_EXTENSIONS = {
    ".csv", ".xlsx", ".xls", ".parquet",
    ".png", ".jpg", ".jpeg", ".webp",
    ".wav", ".mp3", ".flac"
}


def inspect_csv(file_path):
    path = Path(file_path)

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


def inspect_directory(directory_path):
    path = Path(directory_path)

    if not path.is_dir():
        raise NotADirectoryError(path)

    counts = {ext: 0 for ext in sorted(SUPPORTED_EXTENSIONS)}
    total = 0

    # Only inspect the immediate directory level.
    # This avoids accidentally scanning large model or environment folders.
    for item in path.iterdir():
        if item.is_file() and item.suffix.lower() in counts:
            counts[item.suffix.lower()] += 1
            total += 1

    return {
        "directory": str(path.resolve()),
        "total_supported_files": total,
        "files_by_extension": {
            ext: count for ext, count in counts.items() if count
        }
    }