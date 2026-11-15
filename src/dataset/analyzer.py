from pathlib import Path
import json
import pandas as pd
import numpy as np
from src.dataset.schema_profiler import UniversalSchemaProfiler


class DatasetAnalyzer:

    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(self.dataset_path)

        if self.dataset_path.suffix.lower() != ".csv":
            raise ValueError("Format yang didukung saat ini hanya CSV.")

        self.df = pd.read_csv(
            self.dataset_path,
            sep=None,
            engine="python"
        )

    def analyze(self, target_column=None):
        df = self.df

        if target_column is not None:
            if (
                not isinstance(target_column, str)
                or target_column not in df.columns
            ):
                raise ValueError(
                    f"Target column '{target_column}' does not exist."
                )

        profile_target = target_column

        schema_profile = UniversalSchemaProfiler(df).profile(
            target_column=profile_target
        )

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        missing = df.isna().sum()
        duplicate_count = int(df.duplicated().sum())

        numeric_stats = {}

        for column in numeric_columns:
            numeric_stats[column] = {
                "mean": self._safe_number(df[column].mean()),
                "median": self._safe_number(df[column].median()),
                "std": self._safe_number(df[column].std()),
                "min": self._safe_number(df[column].min()),
                "max": self._safe_number(df[column].max())
            }

        categorical_stats = {}

        for column in categorical_columns:
            categorical_stats[column] = {
                "unique_values": int(df[column].nunique()),
                "top_values": {
                    str(key): int(value)
                    for key, value in
                    df[column].value_counts().head(5).items()
                }
            }

        target_analysis = None

        if profile_target is not None:
            target_series = df[profile_target]
            target_analysis = {
                "column": profile_target,
                "distribution": {
                    str(key): int(value)
                    for key, value in sorted(
                        target_series.value_counts(dropna=True).items(),
                        key=lambda item: str(item[0]),
                    )
                }
            }

        return {
            "dataset": self.dataset_path.name,
            "shape": {
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1])
            },
            "columns": {
                "numeric": numeric_columns,
                "categorical": categorical_columns
            },
            "missing_values": {
                str(key): int(value)
                for key, value in missing.items()
            },
            "duplicate_rows": duplicate_count,
            "numeric_statistics": numeric_stats,
            "categorical_statistics": categorical_stats,
            "target_analysis": target_analysis,
            "schema_profile": schema_profile
        }

    @staticmethod
    def _safe_number(value):
        if pd.isna(value):
            return None
        return float(value)

    def save_report(self, output_dir="reports", target_column=None):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        report = self.analyze(target_column=target_column)

        report_path = output / (
            self.dataset_path.stem + "_analysis.json"
        )

        report_path.write_text(
            json.dumps(report, indent=4, ensure_ascii=False),
            encoding="utf-8"
        )

        return report_path
