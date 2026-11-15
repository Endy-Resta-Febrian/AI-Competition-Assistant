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

    def check_outliers(self, exclude_columns=None):
        """Detect IQR outliers, optionally excluding selected columns."""
        if exclude_columns is None:
            exclude_columns = set()
        elif isinstance(exclude_columns, (str, bytes)):
            raise TypeError("exclude_columns must be an iterable of column names.")
        else:
            exclude_columns = set(exclude_columns)

        unknown_columns = exclude_columns - set(self.df.columns)
        if unknown_columns:
            raise ValueError(
                f"Unknown excluded columns: {sorted(unknown_columns)}"
            )

        results = {}

        numeric = self.df.select_dtypes(include="number").drop(
            columns=list(exclude_columns),
            errors="ignore",
        )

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

    def check_train_test_id_overlap(self, test_dataframe, id_column):
        """
        Check overlapping IDs between train and test datasets.
        Missing IDs are counted separately and excluded from comparison.
        """
        if not isinstance(test_dataframe, pd.DataFrame):
            raise TypeError("test_dataframe must be a pandas DataFrame.")

        if not isinstance(id_column, str) or not id_column.strip():
            raise ValueError("id_column must be a non-empty string.")

        missing_columns = []

        if id_column not in self.df.columns:
            missing_columns.append("train")

        if id_column not in test_dataframe.columns:
            missing_columns.append("test")

        if missing_columns:
            datasets = " and ".join(missing_columns)
            raise ValueError(
                f"ID column '{id_column}' is missing from {datasets} dataset."
            )

        train_ids = self.df[id_column].dropna()
        test_ids = test_dataframe[id_column].dropna()

        overlap = set(train_ids.tolist()).intersection(
            set(test_ids.tolist())
        )

        overlap_count = len(overlap)

        return {
            "overlap_count": int(overlap_count),
            "has_overlap": overlap_count > 0,
            "train_missing_ids": int(self.df[id_column].isna().sum()),
            "test_missing_ids": int(test_dataframe[id_column].isna().sum()),
        }

    def analyze(
        self,
        target=None,
        test_dataframe=None,
        id_column=None
    ):
        if (test_dataframe is None) != (id_column is None):
            raise ValueError(
                "test_dataframe and id_column must be provided together."
            )

        all_outliers = self.check_outliers()

        target_outliers = (
            {target: all_outliers[target]}
            if target is not None and target in all_outliers
            else {}
        )

        feature_outliers = {
            column: details
            for column, details in all_outliers.items()
            if column != target
        }

        result = {
            "missing_values": self.check_missing(),
            "duplicates": self.check_duplicates(),
            "constant_columns": self.check_constant_columns(),
            "outliers": all_outliers,
            "feature_outliers": feature_outliers,
            "target_outliers": target_outliers,
            "potential_leakage": self.check_potential_leakage(target)
        }

        if test_dataframe is not None:
            result["train_test_id_overlap"] = (
                self.check_train_test_id_overlap(
                    test_dataframe,
                    id_column
                )
            )

        return result
