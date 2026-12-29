from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ClassificationModelSelectionResult:
    selected_model_name: str
    selected_model_metrics: dict
    ranking_table: pd.DataFrame
    selection_metric: str
    audit_fraction: float
    evaluated_models: list
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)
    task_type: str = "binary"


class ClassificationModelSelector:
    """
    Select a binary classification model using the audit priority ranking policy.

    Selection uses validation metrics only. This class does not train
    models, predict on test data, or access test labels.
    """

    REQUIRED_COLUMNS = [
        "model_name",
        "normalized_recall_at_k",
        "pr_auc",
        "brier_score",
        "audit_fraction",
    ]

    def __init__(self, expected_audit_fraction=0.05):
        if (
            isinstance(expected_audit_fraction, bool)
            or not isinstance(expected_audit_fraction, (int, float))
            or not 0 < expected_audit_fraction <= 1
        ):
            raise ValueError(
                "expected_audit_fraction must be greater than 0 "
                "and at most 1."
            )

        self.expected_audit_fraction = float(
            expected_audit_fraction
        )

    def select(self, comparison_result):
        if getattr(comparison_result, "task_type", None) != "binary":
            raise ValueError(
                "Pemilihan model prioritas audit hanya mendukung klasifikasi biner."
            )

        table = getattr(
            comparison_result,
            "comparison_table",
            None,
        )

        if not isinstance(table, pd.DataFrame):
            raise TypeError(
                "comparison_table harus berupa pandas DataFrame."
            )

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in table.columns
        ]

        if missing_columns:
            raise ValueError(
                "Kolom hasil perbandingan tidak lengkap: "
                f"{missing_columns}"
            )

        if table.empty:
            raise ValueError(
                "Tidak ada model yang dapat dipilih."
            )

        ranking = table.copy()

        if ranking["audit_fraction"].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).any():
            raise ValueError(
                "Audit fraction tidak boleh berupa boolean."
            )

        if ranking["model_name"].isna().any():
            raise ValueError(
                "Nama model tidak boleh mengandung missing value."
            )

        if ranking["model_name"].duplicated().any():
            raise ValueError(
                "Nama model pada comparison_table harus unik."
            )

        metric_columns = [
            "normalized_recall_at_k",
            "pr_auc",
            "brier_score",
            "audit_fraction",
        ]

        for column in metric_columns:
            ranking[column] = pd.to_numeric(
                ranking[column],
                errors="coerce",
            )

            values = ranking[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Metrik '{column}' mengandung nilai tidak valid."
                )

        for column in [
            "normalized_recall_at_k",
            "pr_auc",
            "brier_score",
        ]:
            if (
                (ranking[column] < 0).any()
                or (ranking[column] > 1).any()
            ):
                raise ValueError(
                    f"Metrik '{column}' harus berada pada rentang 0-1."
                )

        if not np.allclose(
            ranking["audit_fraction"].to_numpy(dtype=float),
            self.expected_audit_fraction,
        ):
            raise ValueError(
                "Audit fraction hasil perbandingan tidak sesuai "
                "dengan konfigurasi selector."
            )

        ranking = ranking.sort_values(
            by=[
                "normalized_recall_at_k",
                "pr_auc",
                "brier_score",
            ],
            ascending=[
                False,
                False,
                True,
            ],
            kind="mergesort",
        ).reset_index(drop=True)

        selected_row = ranking.iloc[0]

        failed_models = list(
            getattr(comparison_result, "failed_models", [])
        )
        errors = dict(
            getattr(comparison_result, "errors", {})
        )
        ranking_model_names = ranking["model_name"].tolist()
        evaluated_models_raw = getattr(
            comparison_result,
            "evaluated_models",
            None,
        )

        if evaluated_models_raw is None:
            evaluated_models = ranking_model_names.copy()
        else:
            if not isinstance(evaluated_models_raw, (list, tuple)):
                raise TypeError(
                    "evaluated_models harus berupa list atau tuple."
                )

            evaluated_models = list(evaluated_models_raw)

            try:
                evaluated_models_set = set(evaluated_models)
                ranking_model_names_set = set(ranking_model_names)
            except TypeError as exc:
                raise ValueError(
                    "Nama model dalam evaluated_models harus hashable."
                ) from exc

            if len(evaluated_models_set) != len(evaluated_models):
                raise ValueError(
                    "Nama model dalam evaluated_models tidak boleh duplikat."
                )

            if evaluated_models_set != ranking_model_names_set:
                raise ValueError(
                    "evaluated_models tidak konsisten dengan "
                    "model_name pada comparison_table."
                )

        return ClassificationModelSelectionResult(
            selected_model_name=selected_row["model_name"],
            selected_model_metrics=(
                selected_row.drop("model_name").to_dict()
            ),
            ranking_table=ranking,
            selection_metric="normalized_recall_at_k",
            audit_fraction=self.expected_audit_fraction,
            evaluated_models=evaluated_models,
            failed_models=failed_models,
            errors=errors,
        )
