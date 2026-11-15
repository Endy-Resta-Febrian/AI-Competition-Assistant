from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.evaluation.metric_registry import EvaluationMetricRegistry


class MetricRanker:
    """Ranks evaluated models using competition metric configuration."""

    def __init__(self, registry=None):
        self.registry = (
            registry
            if registry is not None
            else EvaluationMetricRegistry()
        )

        if not isinstance(self.registry, EvaluationMetricRegistry):
            raise TypeError(
                "registry must be an EvaluationMetricRegistry."
            )

    def rank(
        self,
        comparison_table,
        metric_name,
        task_type,
        tie_breakers=None,
    ):
        if not isinstance(comparison_table, pd.DataFrame):
            raise TypeError(
                "comparison_table must be a pandas DataFrame."
            )

        if comparison_table.empty:
            raise ValueError(
                "comparison_table must not be empty."
            )

        if "model_name" not in comparison_table.columns:
            raise ValueError(
                "comparison_table must contain model_name."
            )

        model_names = comparison_table["model_name"]

        if model_names.isna().any():
            raise ValueError(
                "model_name must not contain missing values."
            )

        if model_names.map(
            lambda value: not isinstance(value, str) or not value.strip()
        ).any():
            raise ValueError(
                "model_name must contain non-empty strings."
            )

        if model_names.duplicated().any():
            raise ValueError(
                "model_name values must be unique."
            )

        primary = self.registry.validate(
            metric_name,
            task_type=task_type,
        )

        if tie_breakers is None:
            tie_breakers = ()

        if (
            not isinstance(tie_breakers, Sequence)
            or isinstance(tie_breakers, (str, bytes))
        ):
            raise TypeError(
                "tie_breakers must be a sequence of metric names."
            )

        definitions = [primary]
        canonical_names = {primary.name}

        for name in tie_breakers:
            definition = self.registry.validate(
                name,
                task_type=task_type,
            )

            if definition.name in canonical_names:
                raise ValueError(
                    f"Metric '{definition.name}' is duplicated in "
                    "primary metric and tie-breakers."
                )

            canonical_names.add(definition.name)
            definitions.append(definition)

        metric_columns = [item.name for item in definitions]

        missing_columns = [
            name for name in metric_columns
            if name not in comparison_table.columns
        ]

        if missing_columns:
            raise ValueError(
                "Comparison table is missing configured metric columns: "
                f"{missing_columns}. No fallback metric is applied."
            )

        ranked = comparison_table.copy()

        for definition in definitions:
            values = ranked[definition.name]

            if values.isna().any():
                raise ValueError(
                    f"Metric '{definition.name}' contains missing values. "
                    "Model ranking is blocked."
                )

            if values.map(
                lambda value: isinstance(value, (bool, np.bool_))
            ).any():
                raise ValueError(
                    f"Metric '{definition.name}' must be numeric, "
                    "not boolean."
                )

            numeric = pd.to_numeric(values, errors="coerce")
            numeric_array = numeric.to_numpy(dtype=float)

            if not np.isfinite(numeric_array).all():
                raise ValueError(
                    f"Metric '{definition.name}' contains non-finite "
                    "or non-numeric values."
                )

            ranked[definition.name] = numeric

        sort_columns = [item.name for item in definitions]
        ascending = [
            item.direction == "minimize"
            for item in definitions
        ]

        return ranked.sort_values(
            by=sort_columns,
            ascending=ascending,
            kind="mergesort",
        ).reset_index(drop=True)

    def select_best(
        self,
        comparison_table,
        metric_name,
        task_type,
        tie_breakers=None,
    ):
        ranked = self.rank(
            comparison_table=comparison_table,
            metric_name=metric_name,
            task_type=task_type,
            tie_breakers=tie_breakers,
        )

        return ranked.iloc[0].to_dict()
