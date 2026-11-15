from dataclasses import dataclass, field

import pandas as pd

from src.evaluation.regression_metrics import RegressionMetrics


@dataclass
class ModelComparisonResult:
    comparison_table: pd.DataFrame
    best_model_name: str
    best_model_metrics: dict
    evaluated_models: list
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)


class ModelComparison:

    def compare(self, training_result, preprocessing_result):

        if not hasattr(training_result, "models"):
            raise TypeError(
                "Training result tidak memiliki atribut models."
            )

        required_attributes = [
            "X_validation",
            "y_validation"
        ]

        for attribute in required_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    "Preprocessing result tidak valid. "
                    f"Atribut '{attribute}' tidak ditemukan."
                )

        X_validation = preprocessing_result.X_validation
        y_validation = preprocessing_result.y_validation

        if X_validation is None or y_validation is None:
            raise ValueError(
                "Validation data tidak boleh None."
            )

        if len(X_validation) == 0:
            raise ValueError(
                "Validation data tidak boleh kosong."
            )

        if X_validation.shape[0] != len(y_validation):
            raise ValueError(
                "Jumlah baris validation features dan target tidak sama."
            )

        if X_validation.shape[1] == 0:
            raise ValueError(
                "Validation data tidak memiliki fitur."
            )

        models = training_result.models

        if not models:
            raise ValueError(
                "Tidak ada model terlatih untuk dibandingkan."
            )

        comparison_rows = []
        evaluated_models = []
        failed_models = []
        errors = {}

        for model_name, model in models.items():
            try:
                predictions = model.predict(X_validation)

                metrics = RegressionMetrics.calculate(
                    y_true=y_validation,
                    y_pred=predictions,
                    feature_count=X_validation.shape[1]
                )

                comparison_rows.append({
                    "model_name": model_name,
                    **metrics
                })

                evaluated_models.append(model_name)

            except Exception as error:
                failed_models.append(model_name)
                errors[model_name] = (
                    f"{type(error).__name__}: {error}"
                )

        if not comparison_rows:
            raise RuntimeError(
                "Semua model gagal dievaluasi. "
                f"Detail error: {errors}"
            )

        comparison_table = pd.DataFrame(comparison_rows)

        comparison_table = comparison_table.sort_values(
            by="rmse",
            ascending=True
        ).reset_index(drop=True)

        best_model_name = comparison_table.iloc[0]["model_name"]

        best_model_metrics = (
            comparison_table.iloc[0]
            .drop("model_name")
            .to_dict()
        )

        return ModelComparisonResult(
            comparison_table=comparison_table,
            best_model_name=best_model_name,
            best_model_metrics=best_model_metrics,
            evaluated_models=evaluated_models,
            failed_models=failed_models,
            errors=errors
        )
