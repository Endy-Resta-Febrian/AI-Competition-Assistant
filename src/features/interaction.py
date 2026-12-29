"""Statistical feature interaction analysis for tabular datasets."""

from __future__ import annotations

import math
import warnings as python_warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.dataset.schema_profiler import UniversalSchemaProfiler


class FeatureInteractionAnalyzer:
    """Test whether feature interactions add information beyond main effects."""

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
        max_categories=20,
        max_interaction_terms=100,
        max_design_columns=200,
        max_pairs=500,
        min_samples=30,
        max_iterations=500,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if dataframe.empty:
            raise ValueError("dataframe must not be empty.")
        if not dataframe.columns.is_unique:
            raise ValueError("Duplicate DataFrame columns are not supported.")
        if target_column not in dataframe.columns:
            raise ValueError(f"Target '{target_column}' does not exist.")
        if task_type not in {"regression", "classification"}:
            raise ValueError(
                "task_type must be regression or classification."
            )
        if schema_profile is not None and declared_roles:
            raise ValueError(
                "Pass schema_profile or declared_roles, not both."
            )
        if declared_roles is not None and not isinstance(declared_roles, dict):
            raise TypeError("declared_roles must be a dictionary.")
        if ordinal_orders is not None and not isinstance(ordinal_orders, dict):
            raise TypeError("ordinal_orders must be a dictionary.")

        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError("alpha must be numeric.")
        if not math.isfinite(float(alpha)) or not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")

        integer_parameters = {
            "random_state": random_state,
            "max_categories": max_categories,
            "max_interaction_terms": max_interaction_terms,
            "max_design_columns": max_design_columns,
            "max_pairs": max_pairs,
            "min_samples": min_samples,
            "max_iterations": max_iterations,
        }

        for name, value in integer_parameters.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        if max_categories < 2:
            raise ValueError("max_categories must be at least 2.")
        if max_interaction_terms < 1:
            raise ValueError("max_interaction_terms must be positive.")
        if max_design_columns < 3:
            raise ValueError("max_design_columns must be at least 3.")
        if max_pairs < 1:
            raise ValueError("max_pairs must be positive.")
        if min_samples < 5:
            raise ValueError("min_samples must be at least 5.")
        if max_iterations < 10:
            raise ValueError("max_iterations must be at least 10.")

        self.df = dataframe.copy(deep=False)
        self.target_column = target_column
        self.task_type = task_type
        self.alpha = float(alpha)
        self.random_state = random_state
        self.max_categories = max_categories
        self.max_interaction_terms = max_interaction_terms
        self.max_design_columns = max_design_columns
        self.max_pairs = max_pairs
        self.min_samples = min_samples
        self.max_iterations = max_iterations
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
                    f"Ordinal order for '{column}' needs two unique levels."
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

        self.column_lookup, self.schema_entries = (
            self._validate_schema_profile(self.schema_profile)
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
                    "Ambiguous DataFrame column names after string conversion."
                )
            lookup[name] = column

        entries = {}
        allowed = {
            "numerical", "categorical", "ordinal", "datetime",
            "text", "unknown", "identifier", "target",
        }

        for item in columns:
            if not isinstance(item, dict):
                raise ValueError("Schema entries must be dictionaries.")

            name = item.get("column")
            role = item.get("semantic_role")

            if not isinstance(name, str) or not name:
                raise ValueError("Invalid schema column name.")
            if name not in lookup:
                raise ValueError(f"Unknown schema column '{name}'.")
            if name in entries:
                raise ValueError(f"Duplicate schema column '{name}'.")
            if role not in allowed:
                raise ValueError(
                    f"Unsupported semantic role for '{name}': {role}"
                )

            entries[name] = item

        if set(entries) != set(lookup):
            raise ValueError(
                "Schema profile columns do not match the DataFrame."
            )

        target_entry = entries.get(str(self.target_column))
        if (
            target_entry is None
            or target_entry["semantic_role"] != "target"
        ):
            raise ValueError(
                "Schema profile must mark target_column as target."
            )

        return lookup, entries

    @staticmethod
    def _number(value):
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return result if math.isfinite(result) else None

    @staticmethod
    def _independent_design(matrix):
        """Return a full-column-rank basis using pivoted QR."""
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            return matrix[:, :0]

        _, r_matrix, pivots = qr(
            matrix,
            mode="economic",
            pivoting=True,
        )

        diagonal = np.abs(np.diag(r_matrix))
        if diagonal.size == 0:
            return matrix[:, :0]

        tolerance = (
            max(matrix.shape)
            * np.finfo(np.float64).eps
            * float(diagonal.max())
        )
        rank = int(np.sum(diagonal > tolerance))

        selected = np.sort(pivots[:rank])
        return matrix[:, selected]

    def _prepare_target(self):
        series = self.df[self.target_column]

        if self.task_type == "regression":
            converted = pd.to_numeric(series, errors="coerce")
            invalid = series.notna() & converted.isna()

            if invalid.any():
                raise ValueError(
                    "Regression target contains non-numeric values."
                )

            values = converted.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
            valid = np.isfinite(values)

            if (
                int(valid.sum()) < self.min_samples
                or np.unique(values[valid]).size < 2
            ):
                raise ValueError(
                    "Regression target needs enough finite observations "
                    "and at least two distinct values."
                )

            return values, valid, {
                "valid_count": int(valid.sum()),
                "missing_count": int(series.isna().sum()),
                "unique_count": int(np.unique(values[valid]).size),
            }

        codes, labels = pd.factorize(series, sort=False)
        valid = codes >= 0

        if (
            int(valid.sum()) < self.min_samples
            or len(labels) < 2
        ):
            raise ValueError(
                "Classification target needs at least two classes "
                "and sufficient observations."
            )

        return codes.astype(np.int64), valid, {
            "valid_count": int(valid.sum()),
            "missing_count": int(series.isna().sum()),
            "class_count": int(len(labels)),
            "classes": [str(value) for value in labels],
        }

    def _encode_feature(self, schema_entry):
        name = schema_entry["column"]
        role = schema_entry["semantic_role"]
        series = self.df[self.column_lookup[name]]
        warnings = []

        if role in {"text", "unknown"}:
            return {
                "column": name,
                "role": role,
                "supported": False,
                "main": None,
                "valid": np.zeros(len(series), dtype=bool),
                "warnings": [
                    f"Role '{role}' requires separate representation."
                ],
            }

        if role in {"numerical", "datetime"}:
            if role == "datetime":
                parsed = pd.to_datetime(
                    series,
                    errors="coerce",
                    utc=True,
                )
                valid = parsed.notna().to_numpy()
                values = np.full(len(series), np.nan, dtype=np.float64)

                if valid.any():
                    timestamps = parsed.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
                    selected = timestamps[valid]
                    values[valid] = (
                        selected - selected.min()
                    ).astype(np.float64) / 86_400_000_000_000.0
            else:
                converted = pd.to_numeric(series, errors="coerce")
                values = converted.to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )
                valid = np.isfinite(values)

            invalid_count = int(
                (series.notna().to_numpy() & ~valid).sum()
            )

            if invalid_count:
                warnings.append(
                    f"{invalid_count} non-numeric or invalid values excluded."
                )

            if valid.sum() < self.min_samples:
                return {
                    "column": name,
                    "role": role,
                    "supported": False,
                    "main": None,
                    "valid": valid,
                    "warnings": warnings + [
                        "Insufficient valid feature observations."
                    ],
                }

            mean = float(np.mean(values[valid]))
            std = float(np.std(values[valid]))

            if not math.isfinite(std) or std <= 1e-12:
                return {
                    "column": name,
                    "role": role,
                    "supported": False,
                    "main": None,
                    "valid": valid,
                    "warnings": warnings + ["Feature is constant."],
                }

            scaled = np.zeros(len(series), dtype=np.float64)
            scaled[valid] = (values[valid] - mean) / std

            return {
                "column": name,
                "role": role,
                "supported": True,
                "kind": "numeric",
                "main": scaled.reshape(-1, 1),
                "valid": valid,
                "representation": (
                    "standardized_elapsed_days"
                    if role == "datetime"
                    else "standardized_numeric"
                ),
                "warnings": warnings,
            }

        if role == "ordinal":
            if name in self.ordinal_orders:
                mapping = {
                    value: index
                    for index, value in enumerate(
                        self.ordinal_orders[name]
                    )
                }
                converted = series.map(mapping)
                numeric = converted.to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )
                valid = np.isfinite(numeric)
                invalid_count = int(
                    (series.notna().to_numpy() & ~valid).sum()
                )
                if invalid_count:
                    warnings.append(
                        f"{invalid_count} values are outside ordinal order."
                    )
                kind = "numeric"
            elif (
                isinstance(series.dtype, pd.CategoricalDtype)
                and series.dtype.ordered
            ):
                numeric = series.cat.codes.to_numpy(dtype=np.float64)
                valid = numeric >= 0
                kind = "numeric"
            elif pd.api.types.is_numeric_dtype(series.dtype):
                converted = pd.to_numeric(series, errors="coerce")
                numeric = converted.to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )
                valid = np.isfinite(numeric)
                kind = "numeric"
            else:
                warnings.append(
                    "No ordinal order supplied; treating as categorical."
                )
                kind = "categorical"
                numeric = None
                valid = series.notna().to_numpy()

            if kind == "numeric":
                if valid.sum() < self.min_samples:
                    return {
                        "column": name,
                        "role": role,
                        "supported": False,
                        "main": None,
                        "valid": valid,
                        "warnings": warnings + [
                            "Insufficient ordinal observations."
                        ],
                    }

                std = float(np.std(numeric[valid]))
                if std <= 1e-12:
                    return {
                        "column": name,
                        "role": role,
                        "supported": False,
                        "main": None,
                        "valid": valid,
                        "warnings": warnings + ["Ordinal feature is constant."],
                    }

                scaled = np.zeros(len(series), dtype=np.float64)
                scaled[valid] = (
                    numeric[valid] - float(np.mean(numeric[valid]))
                ) / std

                return {
                    "column": name,
                    "role": role,
                    "supported": True,
                    "kind": "numeric",
                    "main": scaled.reshape(-1, 1),
                    "valid": valid,
                    "representation": "ordinal_rank",
                    "warnings": warnings,
                }

        if role == "categorical" or (
            role == "ordinal" and kind == "categorical"
        ):
            codes, levels = pd.factorize(series, sort=False)
            valid = codes >= 0
            category_count = len(levels)

            if category_count < 2:
                return {
                    "column": name,
                    "role": role,
                    "supported": False,
                    "main": None,
                    "valid": valid,
                    "warnings": warnings + [
                        "At least two categories are required."
                    ],
                }

            if category_count > self.max_categories:
                return {
                    "column": name,
                    "role": role,
                    "supported": False,
                    "main": None,
                    "valid": valid,
                    "warnings": warnings + [
                        f"Category count {category_count} exceeds "
                        f"max_categories={self.max_categories}."
                    ],
                }

            # Reference-level coding avoids a redundant all-level basis.
            dummy = (
                codes[:, None] == np.arange(1, category_count)[None, :]
            ).astype(np.float64)

            return {
                "column": name,
                "role": role,
                "supported": True,
                "kind": "categorical",
                "main": dummy,
                "valid": valid,
                "representation": "reference_level_dummy_encoding",
                "category_count": category_count,
                "warnings": warnings,
            }

        raise ValueError(f"Unhandled semantic role '{role}'.")

    @staticmethod
    def _interaction_matrix(left, right):
        if left["kind"] == "numeric" and right["kind"] == "numeric":
            return left["main"] * right["main"]

        if left["kind"] == "numeric" and right["kind"] == "categorical":
            return (
                left["main"][:, :, None]
                * right["main"][:, None, :]
            ).reshape(len(left["valid"]), -1)

        if left["kind"] == "categorical" and right["kind"] == "numeric":
            return (
                left["main"][:, :, None]
                * right["main"][:, None, :]
            ).reshape(len(left["valid"]), -1)

        return (
            left["main"][:, :, None]
            * right["main"][:, None, :]
        ).reshape(len(left["valid"]), -1)

    def _fit_ols(self, design, y):
        coefficients, _, _, _ = np.linalg.lstsq(
            design,
            y,
            rcond=None,
        )
        residual = y - design @ coefficients
        rss = float(np.sum(residual ** 2))
        return rss

    def _regression_test(self, reduced, full, y):
        reduced_rank = reduced.shape[1]
        full_rank = full.shape[1]
        df_num = full_rank - reduced_rank
        df_den = len(y) - full_rank

        if df_num <= 0:
            return None, "interaction_adds_no_independent_terms"
        if df_den <= 0:
            return None, "insufficient_residual_degrees_of_freedom"

        rss_reduced = self._fit_ols(reduced, y)
        rss_full = self._fit_ols(full, y)

        improvement = rss_reduced - rss_full
        total = float(np.sum((y - np.mean(y)) ** 2))
        tolerance = 1e-10 * total
        if improvement < -tolerance:
            return None, "nested_model_fit_inconsistency"

        improvement = max(0.0, improvement)
        mse_full = rss_full / df_den

        # Relative to the target, whose unit may be tiny or huge.
        nothing = np.finfo(np.float64).eps * total
        if rss_full <= nothing:
            if rss_reduced <= 1e-9 * total:
                return None, "full_model_has_near_zero_residual_variance"
            # The interaction explains everything the main effects leave.
            f_statistic, p_value = None, 0.0
        else:
            f_statistic = (improvement / df_num) / mse_full
            p_value = float(stats.f.sf(f_statistic, df_num, df_den))
        partial_r_squared = (
            improvement / rss_reduced
            if rss_reduced > 0 else None
        )

        return {
            "statistic": self._number(f_statistic),
            "statistic_name": "partial_f",
            "p_value": self._number(p_value),
            "degrees_of_freedom": {
                "numerator": int(df_num),
                "denominator": int(df_den),
            },
            "effect_size": self._number(partial_r_squared),
            "effect_size_name": "partial_r_squared",
            "reduced_rss": self._number(rss_reduced),
            "full_rss": self._number(rss_full),
        }, None

    def _multinomial_log_likelihood(self, design, labels, class_count):
        sample_count, parameter_count = design.shape
        parameter_classes = class_count - 1

        if parameter_count * parameter_classes > 5000:
            return None, "classification_parameter_limit_exceeded"

        target = (
            labels[:, None]
            == np.arange(parameter_classes)[None, :]
        ).astype(np.float64)

        def objective(flat_parameters):
            coefficients = flat_parameters.reshape(
                parameter_count,
                parameter_classes,
            )

            eta = design @ coefficients
            logits = np.column_stack([
                eta,
                np.zeros(sample_count, dtype=np.float64),
            ])

            normalizer = logsumexp(logits, axis=1)
            negative_log_likelihood = float(
                np.sum(
                    normalizer
                    - logits[np.arange(sample_count), labels]
                )
            )

            probabilities = np.exp(
                logits - normalizer[:, None]
            )
            gradient = design.T @ (
                probabilities[:, :parameter_classes] - target
            )

            return negative_log_likelihood, gradient.ravel()

        initial = np.zeros(
            parameter_count * parameter_classes,
            dtype=np.float64,
        )

        try:
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": self.max_iterations,
                    "ftol": 1e-10,
                    "gtol": 1e-7,
                    "maxls": 30,
                },
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None, "multinomial_optimization_failed"

        if not result.success or not math.isfinite(float(result.fun)):
            return None, (
                "multinomial_optimization_did_not_converge: "
                + str(result.message)
            )

        return -float(result.fun), None

    def _classification_test(self, reduced, full, labels):
        reduced_rank = reduced.shape[1]
        full_rank = full.shape[1]
        class_count = int(np.unique(labels).size)

        if class_count < 2:
            return None, "fewer_than_two_classes_in_paired_observations"

        df_num = (full_rank - reduced_rank) * (class_count - 1)

        if df_num <= 0:
            return None, "interaction_adds_no_independent_terms"

        if (
            len(labels) <= full_rank * class_count
            or len(labels) < self.min_samples
        ):
            return None, "insufficient_samples_for_classification_model"

        reduced_ll, reduced_error = self._multinomial_log_likelihood(
            reduced, labels, class_count
        )
        if reduced_error:
            return None, "reduced_model: " + reduced_error

        full_ll, full_error = self._multinomial_log_likelihood(
            full, labels, class_count
        )
        if full_error:
            return None, "full_model: " + full_error

        improvement = full_ll - reduced_ll
        tolerance = 1e-8 * max(1.0, abs(reduced_ll))

        if improvement < -tolerance:
            return None, "nested_model_likelihood_inconsistency"

        lr_statistic = max(0.0, 2.0 * improvement)
        p_value = float(stats.chi2.sf(lr_statistic, df_num))

        return {
            "statistic": self._number(lr_statistic),
            "statistic_name": "likelihood_ratio_chi_square",
            "p_value": self._number(p_value),
            "degrees_of_freedom": int(df_num),
            "effect_size": self._number(
                max(0.0, improvement / -reduced_ll) if reduced_ll < 0 else 0.0
            ),
            "effect_size_name": "partial_mcfadden_r_squared",
            "reduced_log_likelihood": self._number(reduced_ll),
            "full_log_likelihood": self._number(full_ll),
            "log_likelihood_improvement": self._number(improvement),
        }, None

    def _analyze_pair(self, left_entry, right_entry, encoded, target, target_valid):
        left_name = left_entry["column"]
        right_name = right_entry["column"]
        left = encoded[left_name]
        right = encoded[right_name]

        item = {
            "feature_1": left_name,
            "feature_2": right_name,
            "role_1": left["role"],
            "role_2": right["role"],
            "status": "SKIPPED",
            "sample_size": 0,
            "interaction_term_count": 0,
            "warnings": list(left["warnings"]) + list(right["warnings"]),
            "test": None,
            "p_value_adjusted": None,
            "significant_after_fdr": False,
        }

        if not left["supported"] or not right["supported"]:
            item["skip_reason"] = "unsupported_or_constant_feature"
            return item

        if left["main"].shape[1] == 0 or right["main"].shape[1] == 0:
            item["skip_reason"] = "empty_feature_encoding"
            return item

        mask = left["valid"] & right["valid"] & target_valid
        sample_size = int(mask.sum())
        item["sample_size"] = sample_size

        if sample_size < self.min_samples:
            item["warnings"].append(
                f"Fewer than {self.min_samples} complete observations."
            )
            item["skip_reason"] = "insufficient_samples"
            return item

        if self.task_type == "regression":
            y = target[mask].astype(np.float64)
            if np.unique(y).size < 2:
                item["skip_reason"] = "constant_target_in_paired_observations"
                return item
        else:
            raw_labels = target[mask]
            _, y = np.unique(raw_labels, return_inverse=True)
            y = y.astype(np.int64)

            if np.unique(y).size < 2:
                item["skip_reason"] = "one_class_in_paired_observations"
                return item

        left_main = left["main"][mask]
        right_main = right["main"][mask]

        interaction = self._interaction_matrix(
            {
                **left,
                "main": left_main,
                "valid": mask,
            },
            {
                **right,
                "main": right_main,
                "valid": mask,
            },
        )

        term_count = int(interaction.shape[1])
        item["interaction_term_count"] = term_count

        if term_count < 1:
            item["skip_reason"] = "no_interaction_terms"
            return item

        if term_count > self.max_interaction_terms:
            item["skip_reason"] = "interaction_term_limit_exceeded"
            item["warnings"].append(
                f"{term_count} terms exceed max_interaction_terms="
                f"{self.max_interaction_terms}."
            )
            return item

        if (
            1 + left_main.shape[1] + right_main.shape[1]
            + term_count > self.max_design_columns
        ):
            item["skip_reason"] = "design_column_limit_exceeded"
            return item

        intercept = np.ones((sample_size, 1), dtype=np.float64)
        reduced_raw = np.column_stack([
            intercept,
            left_main,
            right_main,
        ])
        full_raw = np.column_stack([
            reduced_raw,
            interaction,
        ])

        reduced = self._independent_design(reduced_raw)
        full = self._independent_design(full_raw)

        if self.task_type == "regression":
            test, error = self._regression_test(
                reduced, full, y
            )
        else:
            test, error = self._classification_test(
                reduced, full, y
            )

        if error:
            item["skip_reason"] = error
            item["warnings"].append(error)
            return item

        item["status"] = "ANALYZED"
        item["test"] = test
        return item

    def _apply_fdr(self, pairs):
        valid = [
            (index, pair["test"]["p_value"])
            for index, pair in enumerate(pairs)
            if pair["status"] == "ANALYZED"
            and pair.get("test") is not None
            and pair["test"].get("p_value") is not None
        ]

        ordered = sorted(valid, key=lambda item: item[1])
        count = len(ordered)
        adjusted = [1.0] * count
        running_min = 1.0

        for position in range(count - 1, -1, -1):
            p_value = ordered[position][1]
            rank = position + 1
            running_min = min(
                running_min,
                p_value * count / rank,
            )
            adjusted[position] = min(1.0, running_min)

        for position, (pair_index, _) in enumerate(ordered):
            pairs[pair_index]["p_value_adjusted"] = self._number(
                adjusted[position]
            )
            pairs[pair_index]["significant_after_fdr"] = bool(
                adjusted[position] < self.alpha
            )

    def analyze(self):
        target, target_valid, target_summary = self._prepare_target()

        entries = self.schema_profile["columns"]

        target_entries = [
            item for item in entries
            if item["semantic_role"] == "target"
        ]
        identifier_entries = [
            item for item in entries
            if item["semantic_role"] == "identifier"
        ]

        feature_entries = [
            item for item in entries
            if item["semantic_role"] not in {"target", "identifier"}
        ]

        encoded = {
            item["column"]: self._encode_feature(item)
            for item in feature_entries
        }

        all_combinations = list(combinations(feature_entries, 2))
        selected_combinations = all_combinations[:self.max_pairs]
        untested_pairs = max(
            0,
            len(all_combinations) - len(selected_combinations),
        )

        pairs = [
            self._analyze_pair(
                left,
                right,
                encoded,
                target,
                target_valid,
            )
            for left, right in selected_combinations
        ]

        self._apply_fdr(pairs)

        analyzed = sum(
            item["status"] == "ANALYZED" for item in pairs
        )
        skipped = len(pairs) - analyzed
        significant = [
            item for item in pairs
            if item["significant_after_fdr"]
        ]

        return {
            "schema_version": "1.0",
            "analysis_type": "feature_interaction",
            "task_type": self.task_type,
            "target": self.target_column,
            "alpha": self.alpha,
            "statistical_test": (
                "Nested OLS partial F-test"
                if self.task_type == "regression"
                else "Nested multinomial logistic likelihood-ratio test"
            ),
            "multiple_testing_correction": "Benjamini-Hochberg FDR",
            "dataset": {
                "rows": int(len(self.df)),
                "feature_count": len(feature_entries) + len(identifier_entries),
                "candidate_pairs": len(all_combinations),
                "evaluated_pairs": len(selected_combinations),
                "untested_pairs_due_to_limit": untested_pairs,
            },
            "target_summary": target_summary,
            "configuration": {
                "max_categories": self.max_categories,
                "max_interaction_terms": self.max_interaction_terms,
                "max_design_columns": self.max_design_columns,
                "max_pairs": self.max_pairs,
                "min_samples": self.min_samples,
                "max_iterations": self.max_iterations,
            },
            "summary": {
                "analyzed_pairs": analyzed,
                "skipped_pairs": skipped,
                "significant_interactions_after_fdr": len(significant),
                "total_evaluated_pairs": len(pairs),
            },
            "excluded_columns": {
                "target": [item["column"] for item in target_entries],
                "identifier": [
                    item["column"] for item in identifier_entries
                ],
            },
            "pairs": pairs,
            "significant_interactions": [
                {
                    "feature_1": item["feature_1"],
                    "feature_2": item["feature_2"],
                    "statistic": item["test"]["statistic"],
                    "p_value": item["test"]["p_value"],
                    "p_value_adjusted": item["p_value_adjusted"],
                    "effect_size": item["test"].get("effect_size"),
                }
                for item in significant
            ],
            "interpretation_notes": [
                "A significant interaction indicates additional statistical "
                "information beyond the included main effects.",
                "Statistical interaction does not establish causation.",
                "Regression uses nested OLS and a partial F-test.",
                "Classification uses nested multinomial logistic regression "
                "and a likelihood-ratio test.",
                "Classification optimization can fail under complete or "
                "quasi-complete separation; affected pairs are skipped.",
                "P-values are corrected across successfully analyzed pairs.",
                "Categorical interaction tests depend on reference-level "
                "dummy encoding.",
                "Only candidate pairs within max_pairs are evaluated.",
                "No feature or interaction is automatically added to a model.",
            ],
        }