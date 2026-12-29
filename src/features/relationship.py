"""Semantic-role-aware feature-to-target relationship analysis."""

from __future__ import annotations

import math
import warnings as python_warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import (
    mutual_info_classif,
    mutual_info_regression,
)

from src.dataset.schema_profiler import UniversalSchemaProfiler


class FeatureTargetRelationshipAnalyzer:
    """Analyze statistical associations between tabular features and target."""

    def __init__(
        self,
        dataframe,
        target_column,
        task_type,
        schema_profile=None,
        declared_roles=None,
        ordinal_orders=None,
        alpha=0.05,
        random_state=42,
        max_categories=100,
        n_neighbors=3,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if dataframe.empty:
            raise ValueError("dataframe must not be empty.")
        if target_column not in dataframe.columns:
            raise ValueError(f"Target '{target_column}' does not exist.")
        if task_type not in {"regression", "classification"}:
            raise ValueError(
                "task_type must be regression or classification."
            )
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError("alpha must be numeric.")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")
        if isinstance(max_categories, bool) or not isinstance(max_categories, int):
            raise TypeError("max_categories must be an integer.")
        if max_categories < 2:
            raise ValueError("max_categories must be at least 2.")
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int):
            raise TypeError("n_neighbors must be an integer.")
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be positive.")
        if not isinstance(random_state, int) or isinstance(random_state, bool):
            raise TypeError("random_state must be an integer.")
        if schema_profile is not None and declared_roles:
            raise ValueError(
                "Pass schema_profile or declared_roles, not both."
            )
        if declared_roles is not None and not isinstance(declared_roles, dict):
            raise TypeError("declared_roles must be a dictionary.")
        if ordinal_orders is not None and not isinstance(ordinal_orders, dict):
            raise TypeError("ordinal_orders must be a dictionary.")

        self.df = dataframe.copy(deep=False)
        self.target = target_column
        self.task_type = task_type
        self.alpha = float(alpha)
        self.random_state = random_state
        self.max_categories = max_categories
        self.n_neighbors = n_neighbors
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
                    f"Ordinal order for '{column}' must contain at least "
                    "two unique levels."
                )

        if schema_profile is None:
            self.schema_profile = UniversalSchemaProfiler(
                self.df
            ).profile(
                target_column=target_column,
                declared_roles=declared_roles,
            )
        else:
            self.schema_profile = schema_profile

        self.column_lookup = self._validate_schema_profile(
            self.schema_profile
        )

    def _validate_schema_profile(self, profile):
        if not isinstance(profile, dict):
            raise TypeError("schema_profile must be a dictionary.")

        columns = profile.get("columns")
        if not isinstance(columns, list):
            raise ValueError("schema_profile must contain columns.")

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
                raise ValueError("Schema column entries must be dictionaries.")

            name = item.get("column")
            role = item.get("semantic_role")

            if not isinstance(name, str) or not name:
                raise ValueError("Schema entry has an invalid column name.")
            if not isinstance(role, str) or not role:
                raise ValueError(
                    f"Missing semantic role for '{name}'."
                )
            if name not in lookup:
                raise ValueError(
                    f"Schema contains unknown column '{name}'."
                )
            if name in entries:
                raise ValueError(
                    f"Duplicate schema entry for '{name}'."
                )

            entries[name] = item

        if set(entries) != set(lookup):
            raise ValueError(
                "Schema profile columns do not match the DataFrame."
            )

        target_entry = entries.get(str(self.target))
        if (
            target_entry is None
            or target_entry["semantic_role"] != "target"
        ):
            raise ValueError(
                "Schema profile must mark target_column as target."
            )

        return lookup

    @staticmethod
    def _number(value):
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _label(value):
        if isinstance(value, (pd.Timestamp,)):
            return value.isoformat()
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def _prepare_target(self):
        original = self.df[self.target]

        if self.task_type == "regression":
            converted = pd.to_numeric(original, errors="coerce")
            invalid = original.notna() & converted.isna()

            if invalid.any():
                raise ValueError(
                    "Regression target contains non-numeric values."
                )

            values = converted.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
            valid = np.isfinite(values)
            count = int(valid.sum())

            if count < 3 or np.unique(values[valid]).size < 2:
                raise ValueError(
                    "Regression target needs at least three finite "
                    "observations and two distinct values."
                )

            return values, valid, {
                "valid_count": count,
                "missing_count": int(original.isna().sum()),
                "non_finite_count": int((converted.notna().to_numpy() & ~valid).sum()),
                "unique_count": int(np.unique(values[valid]).size),
            }

        codes, labels = pd.factorize(original, sort=False)
        valid = codes >= 0

        if len(labels) < 2:
            raise ValueError(
                "Classification target must contain at least two classes."
            )

        return codes.astype(np.int64), valid, {
            "valid_count": int(valid.sum()),
            "missing_count": int(original.isna().sum()),
            "class_count": int(len(labels)),
            "classes": [self._label(value) for value in labels],
            "class_distribution": {
                str(self._label(value)): int((codes == index).sum())
                for index, value in enumerate(labels)
            },
        }

    @staticmethod
    def _numeric_values(series):
        converted = pd.to_numeric(series, errors="coerce")
        values = converted.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        finite = np.isfinite(values)
        invalid = int(
            (series.notna().to_numpy() & ~finite).sum()
        )
        return values, finite, invalid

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

        return None, None, 0, (
            "Ordinal order is not declared. Supply an ordered categorical "
            "dtype or ordinal_orders mapping."
        )

    def _datetime_values(self, series):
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
            nanoseconds = parsed.astype("datetime64[ns, UTC]").astype("int64").to_numpy(
                dtype=np.float64
            )
            selected = nanoseconds[valid]
            values[valid] = (
                selected - selected.min()
            ) / 86_400_000_000_000.0

        return values, valid, invalid

    @staticmethod
    def _groups(values, labels):
        return [
            values[labels == label]
            for label in np.unique(labels)
        ]

    def _group_tests(self, groups):
        methods = {}
        warnings = []

        if len(groups) < 2:
            return methods, ["At least two groups are required."]

        single = sum(len(group) < 2 for group in groups)
        groups = [group for group in groups if len(group) >= 2]
        if len(groups) < 2:
            return methods, [
                "At least two observations per group are required "
                "for the implemented group-comparison tests."
            ]
        if single:
            warnings.append(
                f"{single} groups with one observation were left out of "
                "the group-comparison tests."
            )
        combined = np.concatenate(groups)
        grand_mean = float(np.mean(combined))
        total_ss = float(np.sum((combined - grand_mean) ** 2))

        between_ss = sum(
            len(group) * (float(np.mean(group)) - grand_mean) ** 2
            for group in groups
        )
        eta_squared = (
            between_ss / total_ss if total_ss > 0 else None
        )

        try:
            with python_warnings.catch_warnings():
                python_warnings.simplefilter("ignore")
                result = stats.f_oneway(*groups)

            methods["anova"] = {
                "statistic": self._number(result.statistic),
                "p_value": self._number(result.pvalue),
                "effect_size": self._number(eta_squared),
                "effect_size_name": "eta_squared",
                "assumption_note": (
                    "Independence, approximate within-group normality, "
                    "and variance homogeneity are not automatically verified."
                ),
            }
        except (ValueError, FloatingPointError):
            warnings.append("ANOVA could not be calculated for these groups.")

        try:
            with python_warnings.catch_warnings():
                python_warnings.simplefilter("ignore")
                result = stats.kruskal(*groups)

            n = len(combined)
            k = len(groups)
            epsilon = (
                max(0.0, min(1.0, (result.statistic - k + 1) / (n - k)))
                if n > k else None
            )

            methods["kruskal"] = {
                "statistic": self._number(result.statistic),
                "p_value": self._number(result.pvalue),
                "effect_size": self._number(epsilon),
                "effect_size_name": "epsilon_squared",
                "assumption_note": (
                    "Independent observations are assumed. A median "
                    "interpretation also requires similarly shaped distributions."
                ),
            }
        except (ValueError, FloatingPointError):
            warnings.append(
                "Kruskal-Wallis could not be calculated for these groups."
            )

        return methods, warnings

    def _numeric_relationship(self, values, target, target_valid, role):
        valid = target_valid & np.isfinite(values)
        x = values[valid]
        y = target[valid]

        result = {
            "sample_size": int(len(x)),
            "methods": {},
            "warnings": [],
        }

        if len(x) < 3:
            result["warnings"].append(
                "Fewer than three paired observations are available."
            )
            return result

        if np.unique(x).size < 2:
            result["warnings"].append(
                "Feature is constant in the paired observations."
            )
            return result

        if self.task_type == "regression":
            if np.unique(y).size < 2:
                result["warnings"].append(
                    "Target is constant in the paired observations."
                )
                return result

            for method, function in (
                ("pearson", stats.pearsonr),
                ("spearman", stats.spearmanr),
            ):
                try:
                    with python_warnings.catch_warnings():
                        python_warnings.simplefilter("ignore")
                        test = function(x, y)

                    coefficient = self._number(test.statistic)
                    result["methods"][method] = {
                        "statistic": coefficient,
                        "p_value": self._number(test.pvalue),
                        "effect_size": coefficient,
                        "effect_size_name": "correlation_coefficient",
                    }
                except (ValueError, FloatingPointError):
                    result["warnings"].append(
                        f"{method} could not be calculated."
                    )

            try:
                if len(x) >= self.n_neighbors + 1:
                    score = mutual_info_regression(
                        x.reshape(-1, 1),
                        y,
                        discrete_features=False,
                        n_neighbors=min(self.n_neighbors, len(x) - 1),
                        random_state=self.random_state,
                    )[0]

                    result["methods"]["mutual_information"] = {
                        "score": self._number(score),
                        "p_value": None,
                        "effect_size": self._number(score),
                        "effect_size_name": "mutual_information",
                        "note": "Non-negative dependence score; not a p-value.",
                    }
                else:
                    result["warnings"].append(
                        "Insufficient samples for mutual information."
                    )
            except (ValueError, FloatingPointError):
                result["warnings"].append(
                    "Mutual information regression failed for this feature."
                )

        else:
            groups = self._groups(x, y)
            group_methods, group_warnings = self._group_tests(groups)
            result["methods"].update(group_methods)
            result["warnings"].extend(group_warnings)

            try:
                if len(x) >= self.n_neighbors + 1:
                    score = mutual_info_classif(
                        x.reshape(-1, 1),
                        y.astype(np.int64),
                        discrete_features=False,
                        n_neighbors=min(self.n_neighbors, len(x) - 1),
                        random_state=self.random_state,
                    )[0]

                    result["methods"]["mutual_information"] = {
                        "score": self._number(score),
                        "p_value": None,
                        "effect_size": self._number(score),
                        "effect_size_name": "mutual_information",
                        "note": "Non-negative dependence score; not a p-value.",
                    }
                else:
                    result["warnings"].append(
                        "Insufficient samples for mutual information."
                    )
            except (ValueError, FloatingPointError):
                result["warnings"].append(
                    "Mutual information classification failed for this feature."
                )

        if role == "datetime":
            result["representation"] = "elapsed_days_from_first_valid_timestamp"
        elif role == "ordinal":
            result["representation"] = "declared_or_numeric_order"

        return result

    def _categorical_relationship(
        self,
        series,
        target,
        target_valid,
    ):
        mask = target_valid & series.notna().to_numpy()
        values = series.to_numpy()[mask]
        y = target[mask]

        codes, levels = pd.factorize(values, sort=False)
        category_count = len(levels)

        result = {
            "sample_size": int(mask.sum()),
            "category_count": int(category_count),
            "methods": {},
            "warnings": [],
        }

        if category_count < 2:
            result["warnings"].append(
                "At least two observed categories are required."
            )
            return result

        if category_count > self.max_categories:
            result["warnings"].append(
                f"Category count {category_count} exceeds max_categories "
                f"{self.max_categories}; analysis was skipped."
            )
            result["skip_reason"] = "high_cardinality"
            return result

        if self.task_type == "regression":
            groups = self._groups(y, codes)
            methods, warnings = self._group_tests(groups)
            result["methods"].update(methods)
            result["warnings"].extend(warnings)
            return result

        class_values, class_codes = np.unique(y, return_inverse=True)
        class_count = int(class_values.size)
        table = np.zeros(
            (category_count, class_count),
            dtype=np.int64,
        )
        np.add.at(table, (codes, class_codes), 1)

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

            result["methods"]["chi_square"] = {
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
                result["warnings"].append(
                    "Some expected contingency-table frequencies are below 5; "
                    "the chi-square approximation may be unreliable."
                )

        except (ValueError, FloatingPointError, ZeroDivisionError):
            result["warnings"].append(
                "Chi-square association could not be calculated."
            )

        return result

    def _analyze_feature(self, schema_column, target, target_valid):
        name = schema_column["column"]
        role = schema_column["semantic_role"]
        series = self.df[self.column_lookup[name]]

        item = {
            "column": name,
            "semantic_role": role,
            "status": "SKIPPED",
            "sample_size": 0,
            "methods": {},
            "warnings": [],
        }

        if role == "numerical":
            values, feature_valid, invalid = self._numeric_values(series)
            result = self._numeric_relationship(
                values, target, target_valid, role
            )
            result["invalid_or_non_finite_count"] = invalid

        elif role == "ordinal":
            values, feature_valid, invalid, warning = (
                self._ordinal_values(name, series)
            )
            if warning:
                item["warnings"].append(warning)
                item["skip_reason"] = "ordinal_order_not_defined"
                return item

            result = self._numeric_relationship(
                values, target, target_valid, role
            )
            result["invalid_or_non_finite_count"] = invalid

        elif role == "datetime":
            values, feature_valid, invalid = self._datetime_values(series)
            result = self._numeric_relationship(
                values, target, target_valid, role
            )
            result["invalid_or_non_finite_count"] = invalid

        elif role == "categorical":
            result = self._categorical_relationship(
                series, target, target_valid
            )

        elif role in {"text", "unknown"}:
            item["warnings"].append(
                "Text vectorization or explicit semantic resolution is "
                "required before relationship analysis."
                if role == "text"
                else "Unknown semantic role; relationship method was not inferred."
            )
            item["skip_reason"] = "unsupported_semantic_role"
            return item

        else:
            item["warnings"].append(
                f"Semantic role '{role}' is not supported."
            )
            item["skip_reason"] = "unsupported_semantic_role"
            return item

        item.update(result)
        if item.get("methods"):
            item["status"] = "ANALYZED"
        else:
            item["skip_reason"] = item.get(
                "skip_reason",
                "no_valid_statistical_method",
            )

        return item

    def _apply_fdr(self, features):
        """Benjamini-Hochberg correction separately for each test method."""
        method_entries = {}

        for feature_index, feature in enumerate(features):
            for method, result in feature.get("methods", {}).items():
                p_value = result.get("p_value")
                if p_value is not None:
                    method_entries.setdefault(method, []).append(
                        (feature_index, p_value)
                    )

        for method, entries in method_entries.items():
            ordered = sorted(entries, key=lambda item: item[1])
            count = len(ordered)
            adjusted = [1.0] * count
            running_min = 1.0

            for position in range(count - 1, -1, -1):
                rank = position + 1
                p_value = ordered[position][1]
                running_min = min(
                    running_min,
                    p_value * count / rank,
                )
                adjusted[position] = min(1.0, running_min)

            for position, (feature_index, _) in enumerate(ordered):
                method_result = features[feature_index]["methods"][method]
                method_result["p_value_adjusted"] = self._number(
                    adjusted[position]
                )
                method_result["significant_after_fdr"] = bool(
                    adjusted[position] < self.alpha
                )

    def analyze(self):
        target, target_valid, target_summary = self._prepare_target()

        target_entries = [
            item for item in self.schema_profile["columns"]
            if item["semantic_role"] == "target"
        ]
        identifier_entries = [
            item for item in self.schema_profile["columns"]
            if item["semantic_role"] == "identifier"
        ]

        feature_entries = [
            item for item in self.schema_profile["columns"]
            if item["semantic_role"] not in {"target", "identifier"}
        ]

        features = [
            self._analyze_feature(item, target, target_valid)
            for item in feature_entries
        ]

        self._apply_fdr(features)

        analyzed = sum(item["status"] == "ANALYZED" for item in features)
        skipped = len(features) - analyzed

        return {
            "schema_version": "1.0",
            "analysis_type": "feature_target_relationship",
            "task_type": self.task_type,
            "target": self.target,
            "alpha": self.alpha,
            "multiple_testing_correction": "Benjamini-Hochberg FDR per method",
            "dataset": {
                "rows": int(len(self.df)),
                "feature_count": len(feature_entries),
            },
            "target_summary": target_summary,
            "summary": {
                "analyzed_features": analyzed,
                "skipped_features": skipped,
                "total_features": len(feature_entries),
            },
            "excluded_columns": {
                "target": [item["column"] for item in target_entries],
                "identifier": [
                    item["column"] for item in identifier_entries
                ],
            },
            "features": features,
            "interpretation_notes": [
                "Statistical association does not establish causation.",
                "P-values are adjusted separately within each statistical method.",
                "ANOVA assumptions and Kruskal-Wallis distribution-shape "
                "conditions are not automatically certified.",
                "Mutual information is a non-negative dependence score, "
                "not a p-value or signed effect size.",
                "Text and unresolved unknown features are not vectorized "
                "automatically.",
            ],
        }