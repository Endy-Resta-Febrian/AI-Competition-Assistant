import pandas as pd


class DescriptiveStatistics:

    def __init__(self, dataframe):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        self.df = dataframe.copy()

    def analyze_numeric(self):
        results = {}

        numeric_columns = self.df.select_dtypes(
            include="number"
        ).columns

        for column in numeric_columns:
            series = self.df[column].dropna()

            if series.empty:
                results[str(column)] = {
                    "count": 0,
                    "missing": int(self.df[column].isna().sum()),
                    "statistics": None,
                    "warning": "Seluruh nilai kolom kosong."
                }
                continue

            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))

            results[str(column)] = {
                "count": int(series.count()),
                "missing": int(self.df[column].isna().sum()),
                "unique": int(series.nunique()),
                "statistics": {
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "std": (
                        float(series.std())
                        if pd.notna(series.std()) else None
                    ),
                    "variance": (
                        float(series.var())
                        if pd.notna(series.var()) else None
                    ),
                    "min": float(series.min()),
                    "q1": q1,
                    "q2": float(series.quantile(0.50)),
                    "q3": q3,
                    "max": float(series.max()),
                    "iqr": float(q3 - q1)
                },
                "warning": (
                    "Kolom konstan."
                    if series.nunique() <= 1
                    else None
                )
            }

        return results

    def analyze_categorical(self):
        results = {}

        categorical_columns = self.df.select_dtypes(
            exclude="number"
        ).columns

        for column in categorical_columns:
            series = self.df[column].dropna()

            results[str(column)] = {
                "count": int(series.count()),
                "missing": int(self.df[column].isna().sum()),
                "unique": int(series.nunique()),
                "top_values": {
                    str(key): int(value)
                    for key, value in series.value_counts(
                        dropna=True
                    ).head(10).items()
                }
            }

        return results

    def analyze(self):
        all_missing = {}

        for column in self.df.columns:
            if self.df[column].isna().all():
                all_missing[str(column)] = {
                    "count": 0,
                    "missing": int(self.df[column].isna().sum()),
                    "unique": 0,
                    "statistics": None,
                    "warning": "Seluruh nilai kolom kosong."
                }

        numeric = self.analyze_numeric()
        categorical = self.analyze_categorical()

        # Kolom yang seluruh nilainya kosong tidak dimasukkan
        # sebagai kategori, tetapi tetap dilaporkan.
        for column in all_missing:
            numeric.pop(column, None)
            categorical.pop(column, None)

        return {
            "dataset": {
                "rows": int(len(self.df)),
                "columns": int(len(self.df.columns))
            },
            "numeric": numeric,
            "categorical": categorical,
            "all_missing_columns": all_missing
        }
