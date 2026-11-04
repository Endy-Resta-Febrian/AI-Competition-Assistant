import pandas as pd


class DataQualityChecker:

    def __init__(self, dataframe):
        self.df = dataframe.copy()

    def check_missing(self):
        result = {}

        for column in self.df.columns:
            count = int(self.df[column].isna().sum())

            result[column] = {
                "count": count,
                "percentage": float(
                    round(count / len(self.df) * 100, 2)
                ) if len(self.df) else 0.0
            }

        return result

    def check_duplicates(self):
        duplicate_count = int(self.df.duplicated().sum())

        return {
            "duplicate_rows": duplicate_count,
            "percentage": float(
                round(self.df.duplicated().mean() * 100, 2)
            ) if len(self.df) else 0.0
        }

    def check_constant_columns(self):
        return [
            column
            for column in self.df.columns
            if self.df[column].nunique(dropna=False) <= 1
        ]

    def check_outliers(self):
        results = {}

        numeric = self.df.select_dtypes(include="number")

        for column in numeric.columns:
            series = numeric[column].dropna()

            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            count = int(
                ((series < lower) | (series > upper)).sum()
            )

            results[column] = {
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "outlier_count": count,
                "percentage": float(
                    round(count / len(series) * 100, 2)
                )
            }

        return results

    def check_potential_leakage(self, target=None):
        suspicious = []

        if target is None or target not in self.df.columns:
            return suspicious

        keywords = [
            "prediction",
            "predicted",
            "target",
            "label",
            "outcome",
            "future",
            "result"
        ]

        for column in self.df.columns:
            if column == target:
                continue

            name = column.lower()

            if any(keyword in name for keyword in keywords):
                suspicious.append({
                    "column": column,
                    "reason": (
                        "Nama kolom mengandung kata yang perlu diperiksa"
                    )
                })

        return suspicious

    def analyze(self, target=None):
        return {
            "missing_values": self.check_missing(),
            "duplicates": self.check_duplicates(),
            "constant_columns": self.check_constant_columns(),
            "outliers": self.check_outliers(),
            "potential_leakage": self.check_potential_leakage(target)
        }
