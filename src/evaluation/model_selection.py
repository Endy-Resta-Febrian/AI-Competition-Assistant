from dataclasses import dataclass, field

import pandas as pd

from src.evaluation.cross_validation import (
    RegressionCrossValidator,
)
from src.evaluation.model_comparison import ModelComparison
from src.training.regression_trainer import RegressionTrainer


@dataclass
class ModelSelectionResult:
    selection_table: pd.DataFrame
    selected_model_name: str
    cross_validation_result: object
    training_result: object
    validation_result: object
    evaluated_models: list
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)


class RegressionModelSelector:

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def select(self, preprocessing_result):

        required_attributes = [
            "X_train_raw",
            "y_train",
            "readiness_certificate",
            "X_train",
            "X_validation",
            "y_validation",
        ]

        for attribute in required_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    "Preprocessing result tidak valid. "
                    f"Atribut '{attribute}' tidak ditemukan."
                )

        cross_validator = RegressionCrossValidator(
            n_splits=self.n_splits,
            random_state=self.random_state,
        )

        cv_result = cross_validator.evaluate(
            preprocessing_result.X_train_raw,
            preprocessing_result.y_train,
            readiness_certificate=(
                preprocessing_result.readiness_certificate
            ),
        )

        trainer = RegressionTrainer(
            random_state=self.random_state,
        )

        training_result = trainer.train(preprocessing_result)

        validation_result = ModelComparison().compare(
            training_result,
            preprocessing_result,
        )

        cv_table = cv_result.summary_table.copy()
        validation_table = (
            validation_result.comparison_table.copy()
        )

        selection_table = cv_table.merge(
            validation_table[
                ["model_name", "rmse", "mae", "r2"]
            ].rename(
                columns={
                    "rmse": "validation_rmse",
                    "mae": "validation_mae",
                    "r2": "validation_r2",
                }
            ),
            on="model_name",
            how="inner",
            validate="one_to_one",
        )

        if selection_table.empty:
            raise RuntimeError(
                "Tidak ada model yang berhasil dievaluasi "
                "pada Cross Validation dan validation."
            )

        selection_table = selection_table.sort_values(
            by=[
                "mean_rmse",
                "std_rmse",
                "validation_rmse",
            ],
            ascending=[True, True, True],
            na_position="last",
        ).reset_index(drop=True)

        selected_model_name = (
            selection_table.iloc[0]["model_name"]
        )

        failed_models = sorted(
            set(
                cv_result.failed_models
                + training_result.failed_models
                + validation_result.failed_models
            )
        )

        errors = {}
        errors.update(cv_result.errors)
        errors.update(training_result.errors)
        errors.update(validation_result.errors)

        return ModelSelectionResult(
            selection_table=selection_table,
            selected_model_name=selected_model_name,
            cross_validation_result=cv_result,
            training_result=training_result,
            validation_result=validation_result,
            evaluated_models=selection_table[
                "model_name"
            ].tolist(),
            failed_models=failed_models,
            errors=errors,
        )
