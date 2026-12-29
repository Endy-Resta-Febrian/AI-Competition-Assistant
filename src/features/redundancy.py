"""Semantic-aware feature redundancy and multicollinearity analysis."""

from __future__ import annotations

import math
import warnings as python_warnings

import numpy as np
import pandas as pd
from scipy import stats

from src.dataset.schema_profiler import UniversalSchemaProfiler


class FeatureRedundancyAnalyzer:
    """Analyze pairwise feature association and numerical multicollinearity."""

    NUMERIC_ROLES = {"numerical", "ordinal", "datetime"}
    EXCLUDED_ROLES = {"target", "identifier"}
    UNSUPPORTED_ROLES = {"text", "unknown"}

    def __init__(
        self,
        dataframe,
        schema_profile=None,
        declared_roles=None,
        ordinal_orders=None,
        correlation_threshold=0.90,
        association_threshold=0.80,
        vif_threshold=5.0,
        max_categories=100,
        min_samples=5,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if dataframe.empty:
            raise ValueError("dataframe must not be empty.")
        if dataframe.shape[1] == 0:
            raise ValueError("dataframe must contain columns.")
        if not dataframe.columns.is_unique:
            raise ValueError("Duplicate DataFrame column names are not supported.")

        if schema_profile is not None and declared_roles:
            raise ValueError(
                "Pass schema_profile or declared_roles, not both."
            )
        if declared_roles is not None and not isinstance(declared_roles, dict):
            raise TypeError("declared_roles must be a dictionary.")
        if ordinal_orders is not None and not isinstance(ordinal_orders, dict):
            raise TypeError("ordinal_orders must be a dictionary.")

        self._validate_threshold(
            correlation_threshold, "correlation_threshold"
        )
        self._validate_threshold(
            association_threshold, "association_threshold"
        )

        if (
            isinstance(vif_threshold, bool)
            or not isinstance(vif_threshold, (int, float))
        ):
            raise TypeError("vif_threshold must be numeric.")
        if not math.isfinite(float(vif_threshold)) or vif_threshold <= 1:
            raise ValueError("vif_threshold must be finite and greater than 1.")

        if isinstance(max_categories, bool) or not isinstance(max_categories, int):
            raise TypeError("max_categories must be an integer.")
        if max_categories < 2:
            raise ValueError("max_categories must be at least 2.")

        if isinstance(min_samples, bool) or not isinstance(min_samples, int):
            raise TypeError("min_samples must be an integer.")
        if min_samples < 3:
            raise ValueError("min_samples must be at least 3.")

        self.df = dataframe.copy(deep=False)
        self.correlation_threshold = float(correlation_threshold)
        self.association_threshold = float(association_threshold)
        self.vif_threshold = float(vif_threshold)
        self.max_categories = max_categories
        self.min_samples = min_samples
        self.ordinal_orders = ordinal_orders or {}

        for column, order in self.ordinal_orders.items():
            if column not in self.df.columns:
                raise ValueError(
                    f"Ordinal order references unknown column '{column}'."
                )
            if (
                not isinstance(order, (list, tuple))
                or len(order) < 2
                or len(set(order)) != len(order)
            ):
                raise ValueError(
                    f"Ordinal order for '{column}' must have at least "
                    "two unique levels."
                )

        if schema_profile is None:
            self.schema_profile = UniversalSchemaProfiler(
                self.df
            ).profile(declared_roles=declared_roles)
        else:
            self.schema_profile = schema_profile

        self.column_lookup, self.schema_entries = (
            self._validate_schema_profile(self.schema_profile)
        )

    @staticmethod
    def _validate_threshold(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric.")
        if not math.isfinite(float(value)) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")

    @staticmethod
    def _number(value):
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return result if math.isfinite(result) else None

    def _validate_schema_profile(self, profile):
        if not isinstance(profile, dict):
            raise TypeError("schema_profile must be a dictionary.")

        columns = profile.get("columns")
        if not isinstance(columns, list):
            raise ValueError("schema_profile must contain a columns list.")

        lookup = {}
        for column in self.df.columns:
            name = str(column)
            if name in lookup:
                raise ValueError(
                    "Ambiguous DataFrame columns after string conversion."
                )
            lookup[name] = column

        entries = {}
        for item in columns:
            if not isinstance(item, dict):
                raise ValueError("Schema entries must be dictionaries.")

            name = item.get("column")
            role = item.get("semantic_role")

            if not isinstance(name, str) or not name:
                raise ValueError("Schema entry has an invalid column name.")
            if not isinstance(role, str) or not role:
                raise ValueError(f"Missing semantic role for '{name}'.")
            if name not in lookup:
                raise ValueError(f"Unknown schema column '{name}'.")
            if name in entries:
                raise ValueError(f"Duplicate schema entry '{name}'.")

            entries[name] = item

        if set(entries) != set(lookup):
            raise ValueError(
                "Schema profile columns do not match the DataFrame."
            )

        valid_roles = {
            "numerical", "categorical", "ordinal", "datetime",
            "text", "unknown", "identifier", "target",
        }
        invalid = {
            name: item["semantic_role"]
            for name, item in entries.items()
            if item["semantic_role"] not in valid_roles
        }
        if invalid:
            raise ValueError(f"Unsupported semantic roles: {invalid}")

        return lookup, entries

    @staticmethod
    def _numeric_values(series):
        converted = pd.to_numeric(series, errors="coerce")
        values = converted.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        valid = np.isfinite(values)
        invalid = int(
            (series.notna().to_numpy() & ~valid).sum()
        )
        return values, valid, invalid

    def _ordinal_values(self, column, series):
        if column in self.ordinal_orders:
            mapping = {
                value: index
                for index, value in enumerate(self.ordinal_orders[column])
            }
            converted = series.map(mapping)
            values = converted.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
            valid = np.isfinite(values)
            invalid = int(
                (series.notna().to_numpy() & ~valid).sum()
            )
            return values, valid, invalid, None

        if isinstance(series.dtype, pd.CategoricalDtype):
            if series.dtype.ordered:
                codes = series.cat.codes.to_numpy(dtype=np.float64)
                valid = (codes >= 0) & np.isfinite(codes)
                return codes, valid, 0, None

        if pd.api.types.is_numeric_dtype(series.dtype):
            values, valid, invalid = self._numeric_values(series)
            return values, valid, invalid, None

        # Preserve unordered ordinal data as categories rather than
        # inventing an order that was never supplied.
        return None, None, 0, (
            "Ordinal order is not declared; this feature is treated "
            "as categorical for association analysis."
        )

    @staticmethod
    def _datetime_values(series):
        parsed = pd.to_datetime(
            series,
            errors="coerce",
            utc=True,
        )
        valid = parsed.notna().to_numpy()
        invalid = int(
            (series.notna().to_numpy() & ~valid).sum()
        )

        values = np.full(len(series), np.nan, dtype=np.float64)

        if valid.any():
            nanoseconds = parsed.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
            selected = nanoseconds[valid]
            origin = selected.min()
            values[valid] = (
                selected - origin
            ).astype(np.float64) / 86_400_000_000_000.0

        return values, valid, invalid

    def _represent_feature(self, schema_entry):
        name = schema_entry["column"]
        role = schema_entry["semantic_role"]
        series = self.df[self.column_lookup[name]]
        warnings = []

        if role == "numerical":
            values, valid, invalid = self._numeric_values(series)
            return {
                "kind": "numeric",
                "values": values,
                "valid": valid,
                "invalid_count": invalid,
                "representation": "numeric_values",
                "warnings": warnings,
            }

        if role == "ordinal":
            values, valid, invalid, warning = self._ordinal_values(
                name, series
            )
            if values is not None:
                return {
                    "kind": "numeric",
                    "values": values,
                    "valid": valid,
                    "invalid_count": invalid,
                    "representation": "ordinal_rank",
                    "warnings": warnings,
                }

            if warning:
                warnings.append(warning)

            return {
                "kind": "categorical",
                "values": series.to_numpy(dtype=object),
                "valid": series.notna().to_numpy(),
                "invalid_count": 0,
                "representation": "unordered_categories",
                "warnings": warnings,
            }

        if role == "datetime":
            values, valid, invalid = self._datetime_values(series)
            return {
                "kind": "numeric",
                "values": values,
                "valid": valid,
                "invalid_count": invalid,
                "representation": "elapsed_days_from_first_valid_timestamp",
                "warnings": warnings,
            }

        if role == "categorical":
            return {
                "kind": "categorical",
                "values": series.to_numpy(dtype=object),
                "valid": series.notna().to_numpy(),
                "invalid_count": 0,
                "representation": "category_codes",
                "warnings": warnings,
            }

        return {
            "kind": "unsupported",
            "values": None,
            "valid": np.zeros(len(series), dtype=bool),
            "invalid_count": 0,
            "representation": None,
            "warnings": [
                f"Semantic role '{role}' is not analyzed for redundancy."
            ],
        }

    def _numeric_pair(self, x, y):
        methods = {}
        warnings = []

        if np.unique(x).size < 2 or np.unique(y).size < 2:
            return methods, [
                "At least one feature is constant in paired observations."
            ]

        for name, function in (
            ("pearson", stats.pearsonr),
            ("spearman", stats.spearmanr),
        ):
            try:
                with python_warnings.catch_warnings():
                    python_warnings.simplefilter("ignore")
                    result = function(x, y)

                coefficient = self._number(result.statistic)
                methods[name] = {
                    "statistic": coefficient,
                    "p_value": self._number(result.pvalue),
                    "effect_size": coefficient,
                    "effect_size_name": "correlation_coefficient",
                }
            except (ValueError, FloatingPointError):
                warnings.append(f"{name} could not be calculated.")

        return methods, warnings

    def _categorical_pair(self, left, right):
        methods = {}
        warnings = []

        left_codes, left_levels = pd.factorize(left, sort=False)
        right_codes, right_levels = pd.factorize(right, sort=False)

        row_count = len(left_levels)
        column_count = len(right_levels)

        if row_count < 2 or column_count < 2:
            return methods, [
                "At least two observed categories per feature are required."
            ]

        if (
            row_count > self.max_categories
            or column_count > self.max_categories
        ):
            return methods, [
                "Category count exceeds max_categories; "
                "categorical association was skipped."
            ]

        table = np.zeros(
            (row_count, column_count),
            dtype=np.int64,
        )
        np.add.at(table, (left_codes, right_codes), 1)

        try:
            chi2, p_value, degrees, expected = stats.chi2_contingency(
                table,
                correction=False,
            )

            n = int(table.sum())
            rows, columns = table.shape
            phi_squared = chi2 / n if n else 0.0

            if n > 1:
                phi_corrected = max(
                    0.0,
                    phi_squared
                    - ((columns - 1) * (rows - 1)) / (n - 1),
                )
                rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
                columns_corrected = (
                    columns - ((columns - 1) ** 2) / (n - 1)
                )
                denominator = min(
                    rows_corrected - 1,
                    columns_corrected - 1,
                )
            else:
                phi_corrected = 0.0
                denominator = 0.0

            cramers_v = (
                math.sqrt(phi_corrected / denominator)
                if denominator > 0 else None
            )

            methods["cramers_v"] = {
                "statistic": self._number(chi2),
                "p_value": self._number(p_value),
                "degrees_of_freedom": int(degrees),
                "effect_size": self._number(cramers_v),
                "effect_size_name": "bias_corrected_cramers_v",
                "minimum_expected_frequency": self._number(expected.min()),
                "expected_below_5_fraction": self._number(
                    np.mean(expected < 5)
                ),
            }

            if np.any(expected < 5):
                warnings.append(
                    "Some expected frequencies are below 5; "
                    "the chi-square approximation may be unreliable."
                )

        except (ValueError, FloatingPointError, ZeroDivisionError):
            warnings.append("Cramer's V could not be calculated.")

        return methods, warnings

    def _numeric_categorical_pair(self, numeric, categorical):
        methods = {}
        warnings = []

        codes, levels = pd.factorize(categorical, sort=False)
        category_count = len(levels)

        if category_count < 2:
            return methods, [
                "At least two observed categories are required."
            ]

        if category_count > self.max_categories:
            return methods, [
                "Category count exceeds max_categories; "
                "correlation ratio was skipped."
            ]

        if np.unique(numeric).size < 2:
            return methods, [
                "Numeric feature is constant in paired observations."
            ]

        overall_mean = float(np.mean(numeric))
        total_ss = float(np.sum((numeric - overall_mean) ** 2))

        if total_ss <= 0:
            return methods, ["Total numeric variation is zero."]

        between_ss = 0.0
        for code in range(category_count):
            group = numeric[codes == code]
            if len(group):
                between_ss += (
                    len(group) * (float(np.mean(group)) - overall_mean) ** 2
                )

        # Many small categories explain a number by chance; the adjusted ratio
        # is about zero for unrelated features, like the corrected Cramer's V.
        within = len(numeric) - category_count
        if within < 1:
            return methods, [
                "Almost every row has its own category; "
                "correlation ratio was skipped."
            ]
        raw = min(1.0, max(0.0, between_ss / total_ss))
        eta_squared = max(0.0, 1.0 - (1.0 - raw) * (len(numeric) - 1) / within)
        methods["correlation_ratio"] = {
            "statistic": self._number(math.sqrt(eta_squared)),
            "p_value": None,
            "effect_size": self._number(eta_squared),
            "effect_size_name": "adjusted_eta_squared",
            "note": (
                "Effect size from 0 to 1; not a signed correlation "
                "and not a p-value."
            ),
        }

        return methods, warnings

    def _analyze_pair(self, left_entry, right_entry, representations):
        left_name = left_entry["column"]
        right_name = right_entry["column"]
        left = representations[left_name]
        right = representations[right_name]

        result = {
            "feature_1": left_name,
            "feature_2": right_name,
            "role_1": left_entry["semantic_role"],
            "role_2": right_entry["semantic_role"],
            "status": "SKIPPED",
            "sample_size": 0,
            "methods": {},
            "high_association": False,
            "warnings": list(left["warnings"]) + list(right["warnings"]),
        }

        if left["kind"] == "unsupported" or right["kind"] == "unsupported":
            result["skip_reason"] = "unsupported_semantic_role"
            return result

        mask = left["valid"] & right["valid"]
        n = int(mask.sum())
        result["sample_size"] = n

        if n < self.min_samples:
            result["warnings"].append(
                f"Fewer than {self.min_samples} paired observations."
            )
            result["skip_reason"] = "insufficient_samples"
            return result

        left_values = left["values"][mask]
        right_values = right["values"][mask]

        if left["kind"] == "numeric" and right["kind"] == "numeric":
            methods, warnings = self._numeric_pair(
                left_values.astype(np.float64),
                right_values.astype(np.float64),
            )
        elif left["kind"] == "categorical" and right["kind"] == "categorical":
            methods, warnings = self._categorical_pair(
                left_values,
                right_values,
            )
        elif left["kind"] == "numeric":
            methods, warnings = self._numeric_categorical_pair(
                left_values.astype(np.float64),
                right_values,
            )
        else:
            methods, warnings = self._numeric_categorical_pair(
                right_values.astype(np.float64),
                left_values,
            )

        result["methods"] = methods
        result["warnings"].extend(warnings)

        if not methods:
            result["skip_reason"] = "no_valid_association_method"
            return result

        result["status"] = "ANALYZED"

        for method, details in methods.items():
            effect = details.get("effect_size")
            if effect is None:
                continue

            if method in {"pearson", "spearman"}:
                high = abs(effect) >= self.correlation_threshold
            else:
                high = effect >= self.association_threshold

            if high:
                result["high_association"] = True

        return result

    def _analyze_vif(self, feature_entries):
        numeric_entries = [
            item for item in feature_entries
            if item["semantic_role"] == "numerical"
        ]

        columns = [item["column"] for item in numeric_entries]
        output = {
            "method": "OLS auxiliary regression",
            "threshold": self.vif_threshold,
            "status": "SKIPPED",
            "sample_size": 0,
            "feature_count": len(columns),
            "results": [],
            "note": (
                "VIF measures linear multicollinearity among numerical "
                "features. It does not establish causation or require "
                "automatic feature removal."
            ),
        }

        if len(columns) < 2:
            output["note"] = (
                "At least two numerical features are required for VIF."
            )
            return output

        arrays = []
        for column in columns:
            values, _, _ = self._numeric_values(
                self.df[self.column_lookup[column]]
            )
            arrays.append(values)

        matrix = np.column_stack(arrays)
        complete = np.isfinite(matrix).all(axis=1)
        matrix = matrix[complete]
        n = int(matrix.shape[0])
        output["sample_size"] = n

        variable_mask = np.array([
            np.unique(matrix[:, index]).size >= 2
            for index in range(matrix.shape[1])
        ]) if n else np.zeros(matrix.shape[1], dtype=bool)

        variable_indices = np.flatnonzero(variable_mask)
        constant_indices = np.flatnonzero(~variable_mask)

        for index in constant_indices:
            output["results"].append({
                "feature": columns[index],
                "vif": None,
                "r_squared": None,
                "tolerance": None,
                "status": "SKIPPED",
                "high_vif": False,
                "reason": "constant_feature",
            })

        p = len(variable_indices)

        if p < 2:
            output["note"] = (
                "Fewer than two non-constant numerical features "
                "are available for VIF."
            )
            return output

        if n < max(self.min_samples, p + 2):
            output["note"] = (
                "Insufficient complete observations for a stable "
                "VIF calculation."
            )
            for index in variable_indices:
                output["results"].append({
                    "feature": columns[index],
                    "vif": None,
                    "r_squared": None,
                    "tolerance": None,
                    "status": "SKIPPED",
                    "high_vif": False,
                    "reason": "insufficient_complete_observations",
                })
            return output

        output["status"] = "ANALYZED"

        # VIF does not depend on scale, but least squares drops small columns
        # next to a very large one, such as a timestamp.
        matrix = matrix - matrix.mean(axis=0)
        spread = matrix.std(axis=0)
        matrix = matrix / np.where(spread > 0, spread, 1.0)

        for index in variable_indices:
            y = matrix[:, index]
            other_indices = [
                item for item in variable_indices if item != index
            ]
            predictors = matrix[:, other_indices]

            design = np.column_stack([
                np.ones(n, dtype=np.float64),
                predictors,
            ])

            try:
                coefficients, _, _, _ = np.linalg.lstsq(
                    design, y, rcond=None
                )
                predicted = design @ coefficients
                residual_ss = float(np.sum((y - predicted) ** 2))
                total_ss = float(np.sum((y - np.mean(y)) ** 2))

                if total_ss <= 0:
                    raise ValueError("Feature has zero total variation.")

                r_squared = min(
                    1.0,
                    max(0.0, 1.0 - residual_ss / total_ss),
                )
                tolerance = max(0.0, 1.0 - r_squared)

                if tolerance <= 1e-12:
                    vif = None
                    status = "INFINITE"
                    high_vif = True
                else:
                    vif = 1.0 / tolerance
                    high_vif = vif >= self.vif_threshold
                    status = "HIGH" if high_vif else "OK"

                output["results"].append({
                    "feature": columns[index],
                    "vif": self._number(vif),
                    "r_squared": self._number(r_squared),
                    "tolerance": self._number(tolerance),
                    "status": status,
                    "high_vif": bool(high_vif),
                })

            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                output["results"].append({
                    "feature": columns[index],
                    "vif": None,
                    "r_squared": None,
                    "tolerance": None,
                    "status": "SKIPPED",
                    "high_vif": False,
                    "reason": "vif_calculation_failed",
                })

        return output

    def analyze(self):
        entries = self.schema_profile["columns"]

        feature_entries = [
            item for item in entries
            if item["semantic_role"] not in self.EXCLUDED_ROLES
        ]

        target_columns = [
            item["column"] for item in entries
            if item["semantic_role"] == "target"
        ]
        identifier_columns = [
            item["column"] for item in entries
            if item["semantic_role"] == "identifier"
        ]

        excluded = []
        analyzable_entries = []

        representations = {}
        for item in feature_entries:
            representation = self._represent_feature(item)
            representations[item["column"]] = representation

            if representation["kind"] == "unsupported":
                excluded.append({
                    "column": item["column"],
                    "semantic_role": item["semantic_role"],
                    "reason": "unsupported_semantic_role",
                })
            else:
                analyzable_entries.append(item)

        pairs = []
        for left_index in range(len(feature_entries)):
            for right_index in range(left_index + 1, len(feature_entries)):
                pairs.append(
                    self._analyze_pair(
                        feature_entries[left_index],
                        feature_entries[right_index],
                        representations,
                    )
                )

        analyzed_count = sum(
            item["status"] == "ANALYZED" for item in pairs
        )
        skipped_count = len(pairs) - analyzed_count
        high_pairs = [
            item for item in pairs if item["high_association"]
        ]

        vif = self._analyze_vif(feature_entries)
        high_vif_count = sum(
            item["high_vif"] for item in vif["results"]
        )

        return {
            "schema_version": "1.0",
            "analysis_type": "feature_redundancy",
            "configuration": {
                "correlation_threshold": self.correlation_threshold,
                "association_threshold": self.association_threshold,
                "vif_threshold": self.vif_threshold,
                "max_categories": self.max_categories,
                "min_samples": self.min_samples,
            },
            "dataset": {
                "rows": int(len(self.df)),
                "feature_count": int(len(feature_entries)),
                "analyzable_feature_count": int(len(analyzable_entries)),
            },
            "summary": {
                "total_pairs": len(pairs),
                "analyzed_pairs": analyzed_count,
                "skipped_pairs": skipped_count,
                "high_association_pairs": len(high_pairs),
                "high_vif_features": int(high_vif_count),
            },
            "excluded_columns": {
                "target": target_columns,
                "identifier": identifier_columns,
                "unsupported": excluded,
            },
            "pairs": pairs,
            "vif": vif,
            "high_association_pairs": [
                {
                    "feature_1": item["feature_1"],
                    "feature_2": item["feature_2"],
                    "methods": item["methods"],
                }
                for item in high_pairs
            ],
            "recommendations": [
                (
                    "Review high-association feature pairs for duplicated "
                    "information, but do not remove features automatically."
                ),
                (
                    "Review high-VIF numerical features before using "
                    "linear or coefficient-sensitive models."
                ),
                (
                    "Tree-based models may respond differently to "
                    "multicollinearity than linear models."
                ),
                (
                    "Association and VIF results depend on sample coverage, "
                    "data quality, and semantic-role correctness."
                ),
            ],
            "interpretation_notes": [
                "Association does not establish causation.",
                "Pearson measures linear association; Spearman measures "
                "rank-based monotonic association.",
                "Cramer's V and eta-squared are non-negative association "
                "effect sizes, not signed correlations.",
                "VIF is calculated using complete observations across "
                "numerical features.",
                "Unordered ordinal features are treated as categorical "
                "rather than assigned an invented order.",
                "Text and unknown semantic roles are not automatically "
                "vectorized.",
                "No feature is automatically deleted.",
            ],
        }