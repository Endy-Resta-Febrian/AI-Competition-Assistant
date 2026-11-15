import math

import pandas as pd


class RegressionTargetAnalyzer:
    def __init__(self, dataframe, target):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        if target not in dataframe.columns:
            raise ValueError(f"Kolom target '{target}' tidak ditemukan.")

        self.df = dataframe.copy()
        self.target = target

    @staticmethod
    def _safe_float(value):
        if pd.isna(value):
            return None

        value = float(value)
        return value if math.isfinite(value) else None

    def analyze(self):
        original = self.df[self.target]
        target_series = pd.to_numeric(original, errors="coerce")

        missing_count = int(original.isna().sum())
        invalid_count = int(
            (original.notna() & target_series.isna()).sum()
        )

        if invalid_count > 0:
            return {
                "target": self.target,
                "available": False,
                "missing_count": missing_count,
                "invalid_count": invalid_count,
                "warning": "Target mengandung nilai nonnumerik."
            }

        series = target_series.dropna()
        count = int(series.count())

        if count == 0:
            return {
                "target": self.target,
                "available": False,
                "missing_count": missing_count,
                "invalid_count": 0,
                "warning": "Seluruh nilai target kosong."
            }

        q1 = float(series.quantile(0.25))
        median = float(series.quantile(0.50))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outliers = series[
            (series < lower_bound) | (series > upper_bound)
        ]

        outlier_count = int(len(outliers))

        statistics = {
            "count": count,
            "missing_count": missing_count,
            "invalid_count": invalid_count,
            "mean": self._safe_float(series.mean()),
            "median": self._safe_float(median),
            "standard_deviation": self._safe_float(series.std()),
            "minimum": self._safe_float(series.min()),
            "q1": self._safe_float(q1),
            "q2": self._safe_float(median),
            "q3": self._safe_float(q3),
            "maximum": self._safe_float(series.max()),
            "skewness": self._safe_float(series.skew()),
            "kurtosis": self._safe_float(series.kurtosis())
        }

        outlier_analysis = {
            "method": "IQR",
            "iqr": self._safe_float(iqr),
            "lower_bound": self._safe_float(lower_bound),
            "upper_bound": self._safe_float(upper_bound),
            "count": outlier_count,
            "percentage": self._safe_float(
                outlier_count / count * 100
            )
        }

        feature_correlations = {}
        numeric_columns = self.df.select_dtypes(
            include="number"
        ).columns

        for column in numeric_columns:
            if column == self.target:
                continue

            paired = pd.DataFrame({
                "target": target_series,
                "feature": self.df[column]
            }).dropna()

            sample_size = int(len(paired))
            correlation = None
            warning = None

            if sample_size < 2:
                warning = "Data berpasangan tidak mencukupi."
            elif (
                paired["target"].nunique() <= 1
                or paired["feature"].nunique() <= 1
            ):
                warning = "Korelasi tidak dapat dihitung pada kolom konstan."
            else:
                correlation = self._safe_float(
                    paired["target"].corr(paired["feature"])
                )

            feature_correlations[str(column)] = {
                "correlation": correlation,
                "sample_size": sample_size,
                "warning": warning
            }

        feature_correlations = dict(
            sorted(
                feature_correlations.items(),
                key=lambda item: (
                    item[1]["correlation"] is None,
                    -abs(item[1]["correlation"])
                    if item[1]["correlation"] is not None
                    else 0
                )
            )
        )

        return {
            "target": self.target,
            "available": True,
            "statistics": statistics,
            "outlier_analysis": outlier_analysis,
            "feature_correlations": feature_correlations,
            "warning": None
        }
