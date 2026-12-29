"""Semantic-role-aware statistical profiling for tabular features."""

from __future__ import annotations

import math
from datetime import date, datetime

import numpy as np
import pandas as pd

from src.dataset.schema_profiler import UniversalSchemaProfiler


class FeatureProfiler:
    """Build statistical profiles using UniversalSchemaProfiler roles.

    Target and identifier columns are excluded from ``features`` and listed
    separately in ``excluded_columns``. The input DataFrame is never mutated.
    """

    SUPPORTED_ROLES = {
        "numerical",
        "categorical",
        "ordinal",
        "datetime",
        "text",
        "unknown",
        "identifier",
        "target",
    }

    def __init__(
        self,
        dataframe,
        schema_profile=None,
        target_column=None,
        declared_roles=None,
        top_n=10,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if dataframe.empty:
            raise ValueError("dataframe must contain at least one row and column.")
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")
        if target_column is not None and target_column not in dataframe.columns:
            raise ValueError(f"Target column '{target_column}' does not exist.")
        if declared_roles is not None and not isinstance(declared_roles, dict):
            raise TypeError("declared_roles must be a dictionary.")
        if schema_profile is not None and declared_roles:
            raise ValueError(
                "Pass either schema_profile or declared_roles, not both."
            )

        self.df = dataframe.copy(deep=False)
        self.top_n = top_n

        if schema_profile is None:
            self.schema_profile = UniversalSchemaProfiler(self.df).profile(
                target_column=target_column,
                declared_roles=declared_roles,
            )
        else:
            self.schema_profile = schema_profile

        self._column_lookup = self._validate_schema_profile(
            self.schema_profile
        )

        schema_targets = [
            item["column"]
            for item in self.schema_profile["columns"]
            if item["semantic_role"] == "target"
        ]
        if target_column is not None:
            target_name = str(target_column)
            if target_name not in schema_targets:
                raise ValueError(
                    "schema_profile does not mark target_column as target."
                )

    def _validate_schema_profile(self, schema_profile):
        if not isinstance(schema_profile, dict):
            raise TypeError("schema_profile must be a dictionary.")
        columns = schema_profile.get("columns")
        if not isinstance(columns, list):
            raise ValueError("schema_profile must contain a columns list.")

        lookup = {}
        for original_column in self.df.columns:
            name = str(original_column)
            if name in lookup:
                raise ValueError(
                    "DataFrame column names are ambiguous after string conversion."
                )
            lookup[name] = original_column

        profile_names = []
        for item in columns:
            if not isinstance(item, dict):
                raise ValueError("Each schema column entry must be a dictionary.")
            name = item.get("column")
            role = item.get("semantic_role")
            if not isinstance(name, str) or not name:
                raise ValueError("Each schema column needs a non-empty column name.")
            if not isinstance(role, str) or not role:
                raise ValueError(f"Semantic role is missing for column '{name}'.")
            if name not in lookup:
                raise ValueError(
                    f"Schema profile contains unknown column '{name}'."
                )
            profile_names.append(name)

        if len(profile_names) != len(set(profile_names)):
            raise ValueError("schema_profile contains duplicate column entries.")
        if set(profile_names) != set(lookup):
            missing = sorted(set(lookup) - set(profile_names))
            extra = sorted(set(profile_names) - set(lookup))
            raise ValueError(
                f"schema_profile columns do not match dataframe; missing={missing}, extra={extra}."
            )
        return lookup

    @staticmethod
    def _safe_number(value):
        if value is None or pd.isna(value):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def _safe_label(value):
        if isinstance(value, (pd.Timestamp, datetime, date)):
            return value.isoformat()
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def _base_profile(self, schema_column):
        return {
            "column": schema_column["column"],
            "semantic_role": schema_column["semantic_role"],
            "physical_type": schema_column.get("physical_type"),
            "schema_confidence": self._safe_number(
                schema_column.get("confidence")
            ),
            "row_count": int(schema_column.get("row_count", len(self.df))),
            "non_null_count": int(schema_column.get("non_null_count", 0)),
            "missing_count": int(schema_column.get("missing_count", 0)),
            "missing_ratio": self._safe_number(
                schema_column.get("missing_ratio")
            ),
            "unique_count": int(schema_column.get("unique_count", 0)),
            "unique_ratio": self._safe_number(
                schema_column.get("unique_ratio")
            ),
            "statistics": {},
            "warnings": list(schema_column.get("warnings") or []),
        }

    def _profile_numerical(self, series, result):
        numeric = pd.to_numeric(series, errors="coerce")
        invalid_count = int((series.notna() & numeric.isna()).sum())
        numeric_array = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        finite_mask = np.isfinite(numeric_array)
        non_finite_count = int((numeric.notna().to_numpy() & ~finite_mask).sum())
        values_array = numeric_array[finite_mask]
        values = pd.Series(values_array, dtype="float64")

        result["statistics"] = {
            "valid_count": int(len(values)),
            "invalid_count": invalid_count,
            "non_finite_count": non_finite_count,
            "mean": self._safe_number(values.mean()) if len(values) else None,
            "median": self._safe_number(values.median()) if len(values) else None,
            "standard_deviation": (
                self._safe_number(values.std()) if len(values) >= 2 else None
            ),
            "variance": (
                self._safe_number(values.var()) if len(values) >= 2 else None
            ),
            "minimum": self._safe_number(values.min()) if len(values) else None,
            "q1": self._safe_number(values.quantile(0.25)) if len(values) else None,
            "q2": self._safe_number(values.quantile(0.50)) if len(values) else None,
            "q3": self._safe_number(values.quantile(0.75)) if len(values) else None,
            "maximum": self._safe_number(values.max()) if len(values) else None,
            "iqr": (
                self._safe_number(values.quantile(0.75) - values.quantile(0.25))
                if len(values) else None
            ),
            "skewness": (
                self._safe_number(values.skew()) if len(values) >= 3 else None
            ),
            "kurtosis": (
                self._safe_number(values.kurtosis()) if len(values) >= 4 else None
            ),
            "zero_count": int((values == 0).sum()),
            "negative_count": int((values < 0).sum()),
            "finite_unique_count": int(values.nunique()),
        }

        if invalid_count:
            result["warnings"].append(
                f"{invalid_count} non-missing values could not be converted to numeric."
            )
        if non_finite_count:
            result["warnings"].append(
                f"{non_finite_count} infinite values were excluded from numeric statistics."
            )
        if len(values) == 0:
            result["warnings"].append(
                "No finite numeric values are available for statistics."
            )

    def _profile_categorical(self, series, result, ordered=False):
        non_null = series.dropna()
        if ordered and isinstance(series.dtype, pd.CategoricalDtype):
            counts = series.value_counts(sort=False, dropna=True)
            ordered_levels = list(series.cat.categories)
        else:
            counts = non_null.value_counts(sort=not ordered, dropna=True)
            ordered_levels = list(pd.unique(non_null)) if ordered else None

        total = int(counts.sum())
        top = counts.sort_values(ascending=False, kind="stable").head(self.top_n)
        result["statistics"] = {
            "valid_count": int(len(non_null)),
            "category_count": int(non_null.nunique()),
            "top_categories": [
                {
                    "value": self._safe_label(value),
                    "count": int(count),
                    "proportion": self._safe_number(count / total) if total else None,
                }
                for value, count in top.items()
            ],
            "dominance_ratio": (
                self._safe_number(float(counts.max()) / total)
                if total else None
            ),
            "entropy_bits": (
                self._safe_number(
                    -sum(
                        (count / total) * math.log2(count / total)
                        for count in counts
                        if count > 0
                    )
                ) if total else None
            ),
        }
        if ordered:
            result["statistics"]["ordered_levels"] = [
                self._safe_label(value) for value in ordered_levels
            ]
            if not isinstance(series.dtype, pd.CategoricalDtype):
                result["warnings"].append(
                    "Ordinal order is based on first appearance; declare an ordered categorical dtype to define an explicit order."
                )

    def _profile_datetime(self, series, result):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        invalid_count = int((series.notna() & parsed.isna()).sum())
        valid = parsed.dropna()
        minimum = valid.min() if len(valid) else None
        maximum = valid.max() if len(valid) else None
        span_days = (
            (maximum - minimum).total_seconds() / 86400
            if minimum is not None and maximum is not None else None
        )
        result["statistics"] = {
            "valid_count": int(len(valid)),
            "invalid_count": invalid_count,
            "minimum": minimum.isoformat() if minimum is not None else None,
            "maximum": maximum.isoformat() if maximum is not None else None,
            "span_days": self._safe_number(span_days),
            "unique_count": int(valid.nunique()),
        }
        if invalid_count:
            result["warnings"].append(
                f"{invalid_count} non-missing values could not be parsed as datetime."
            )

    def _profile_text(self, series, result):
        values = series.dropna().astype("string")
        lengths = values.str.len()
        blank_count = int(values.str.strip().eq("").sum())
        words = values.str.split().str.len()
        result["statistics"] = {
            "valid_count": int(len(values)),
            "blank_count": blank_count,
            "mean_character_length": (
                self._safe_number(lengths.mean()) if len(lengths) else None
            ),
            "median_character_length": (
                self._safe_number(lengths.median()) if len(lengths) else None
            ),
            "maximum_character_length": (
                int(lengths.max()) if len(lengths) else None
            ),
            "mean_word_count": (
                self._safe_number(words.mean()) if len(words) else None
            ),
            "unique_text_count": int(values.nunique()),
        }

    def _profile_unknown(self, series, result):
        result["statistics"] = {
            "valid_count": int(series.notna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
            "analysis_status": "limited",
        }
        result["warnings"].append(
            "Semantic role is unknown; role-specific statistics were not inferred."
        )

    def analyze(self):
        features = []
        excluded = {"target": [], "identifier": []}
        role_counts = {}

        for schema_column in self.schema_profile["columns"]:
            name = schema_column["column"]
            role = schema_column["semantic_role"]
            series = self.df[self._column_lookup[name]]

            if role == "target":
                excluded["target"].append(name)
                continue
            if role == "identifier":
                excluded["identifier"].append(name)
                continue

            normalized_role = role if role in self.SUPPORTED_ROLES else "unknown"
            result = self._base_profile(schema_column)
            result["semantic_role"] = normalized_role
            role_counts[normalized_role] = role_counts.get(normalized_role, 0) + 1

            if normalized_role == "numerical":
                self._profile_numerical(series, result)
            elif normalized_role == "categorical":
                self._profile_categorical(series, result, ordered=False)
            elif normalized_role == "ordinal":
                self._profile_categorical(series, result, ordered=True)
            elif normalized_role == "datetime":
                self._profile_datetime(series, result)
            elif normalized_role == "text":
                self._profile_text(series, result)
            else:
                self._profile_unknown(series, result)

            features.append(result)

        return {
            "schema_version": "1.0",
            "analysis_type": "tabular_feature_profile",
            "dataset": {
                "rows": int(self.df.shape[0]),
                "columns": int(self.df.shape[1]),
                "feature_count": len(features),
            },
            "role_counts": role_counts,
            "excluded_columns": excluded,
            "features": features,
        }