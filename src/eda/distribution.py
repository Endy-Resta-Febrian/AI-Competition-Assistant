import pandas as pd
from scipy import stats


class DistributionAnalyzer:
    def __init__(self, dataframe, alpha=0.05):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        if not 0 < alpha < 1:
            raise ValueError("Alpha harus berada antara 0 dan 1.")

        self.df = dataframe.copy()
        self.alpha = alpha

    def analyze_numeric(self):
        results = {}

        numeric_columns = self.df.select_dtypes(include="number").columns
        all_missing_columns = [
            column for column in self.df.columns
            if self.df[column].isna().all()
        ]

        columns = list(dict.fromkeys(
            list(numeric_columns) + all_missing_columns
        ))

        for column in columns:
            series = self.df[column].dropna()
            count = int(series.count())

            if count == 0:
                results[str(column)] = {
                    "count": 0,
                    "skewness": None,
                    "kurtosis": None,
                    "normality": None,
                    "warning": "Seluruh nilai kolom kosong."
                }
                continue

            if series.nunique() <= 1:
                results[str(column)] = {
                    "count": count,
                    "skewness": None,
                    "kurtosis": None,
                    "normality": None,
                    "warning": "Kolom konstan; distribusi tidak dapat diuji."
                }
                continue

            skewness = float(stats.skew(series, bias=False))
            kurtosis = float(stats.kurtosis(series, fisher=True, bias=False))

            normality = {}

            if count >= 3:
                shapiro_sample = series

                if count > 5000:
                    shapiro_sample = series.sample(
                        n=5000,
                        random_state=42
                    )

                shapiro_stat, shapiro_p = stats.shapiro(shapiro_sample)

                normality["shapiro_wilk"] = {
                    "statistic": float(shapiro_stat),
                    "p_value": float(shapiro_p),
                    "sample_size": int(len(shapiro_sample)),
                    "is_normal": bool(shapiro_p >= self.alpha)
                }

            if count >= 8:
                normal_stat, normal_p = stats.normaltest(series)

                normality["dagostino_pearson"] = {
                    "statistic": float(normal_stat),
                    "p_value": float(normal_p),
                    "sample_size": count,
                    "is_normal": bool(normal_p >= self.alpha)
                }

            results[str(column)] = {
                "count": count,
                "skewness": skewness,
                "kurtosis": kurtosis,
                "normality": normality,
                "warning": None
            }

        return results

    def analyze_target_distribution(self, target):
        if target not in self.df.columns:
            raise ValueError(f"Kolom target '{target}' tidak ditemukan.")

        series = self.df[target].dropna()
        counts = sorted(
            series.value_counts(dropna=True).items(),
            key=lambda item: str(item[0]),
        )

        total = int(sum(count for _, count in counts))

        if total == 0:
            return {
                "target": target,
                "count": 0,
                "distribution": {},
                "warning": "Seluruh nilai target kosong."
            }

        distribution = {}

        for value, count in counts:
            distribution[str(value)] = {
                "count": int(count),
                "percentage": float(count / total * 100)
            }

        return {
            "target": target,
            "count": total,
            "unique_values": int(series.nunique()),
            "distribution": distribution,
            "warning": None
        }

    def analyze(self, target=None):
        result = {
            "dataset": {
                "rows": int(len(self.df)),
                "columns": int(len(self.df.columns))
            },
            "alpha": self.alpha,
            "numeric": self.analyze_numeric(),
            "target_distribution": None
        }

        if target is not None:
            result["target_distribution"] = (
                self.analyze_target_distribution(target)
            )

        return result
