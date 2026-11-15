from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import KFold

from src.cleaning.preprocessing import RegressionPreprocessor
from src.dataset.readiness_integration import resolve_readiness_certificate
from src.evaluation.regression_metrics import RegressionMetrics
from src.training.regression_trainer import RegressionTrainer


@dataclass
class CrossValidationResult:
    fold_results: pd.DataFrame
    summary_table: pd.DataFrame
    best_model_name: str
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)
    n_splits: int = 5


class RegressionCrossValidator:

    def __init__(self, n_splits=5, random_state=42):
        if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
            raise ValueError("n_splits minimal harus 2.")

        self.n_splits = n_splits
        self.random_state = random_state

    def evaluate(
        self, X_train_raw, y_train, readiness_certificate=None
    ):
        if not isinstance(X_train_raw, pd.DataFrame):
            raise TypeError(
                "X_train_raw harus berupa pandas DataFrame."
            )

        if X_train_raw.empty:
            raise ValueError("Data training tidak boleh kosong.")

        if X_train_raw.shape[1] == 0:
            raise ValueError("Data training tidak memiliki fitur.")

        if not isinstance(y_train, (pd.Series, np.ndarray, list, tuple)):
            raise TypeError(
                "y_train harus berupa pandas Series atau array satu dimensi."
            )

        y_values = pd.to_numeric(
            pd.Series(y_train), errors="coerce"
        ).to_numpy(dtype=float)

        if len(X_train_raw) != len(y_values):
            raise ValueError(
                "Jumlah baris X_train_raw dan y_train tidak sama."
            )

        if not np.isfinite(y_values).all():
            raise ValueError(
                "y_train harus berisi target numerik yang valid dan finite."
            )

        if len(X_train_raw) < self.n_splits:
            raise ValueError(
                "Jumlah sampel training harus minimal sama dengan n_splits."
            )

        X = X_train_raw.copy()

        numeric_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        if numeric_features:
            X[numeric_features] = X[numeric_features].replace(
                [np.inf, -np.inf],
                np.nan
            )

        y = pd.Series(y_values, index=X.index, name="target")

        preprocessor = RegressionPreprocessor()

        target_column = "__cv_target__"
        while target_column in X.columns:
            target_column += "_"

        fold_df = X.copy()
        fold_df[target_column] = y.to_numpy()

        certificate = resolve_readiness_certificate(
            dataframe=fold_df,
            target=target_column,
            task_type="regression",
            readiness_certificate=readiness_certificate,
            allow_target_alias=True,
        )

        trainer = RegressionTrainer()
        models = trainer._build_models()

        kfold = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        fold_records = []
        failed_models = []
        errors = {}

        for model_name, model in models.items():
            model_fold_records = []

            try:
                base_pipeline = preprocessor.build_pipeline(
                    df=fold_df,
                    target=target_column,
                    model=model,
                    readiness_certificate=certificate,
                    allow_target_alias=True,
                )

                for fold_number, (train_idx, validation_idx) in enumerate(
                    kfold.split(X),
                    start=1
                ):
                    pipeline = clone(base_pipeline)

                    X_fold_train = X.iloc[train_idx]
                    X_fold_validation = X.iloc[validation_idx]

                    y_fold_train = y.iloc[train_idx]
                    y_fold_validation = y.iloc[validation_idx]

                    pipeline.fit(X_fold_train, y_fold_train)
                    predictions = pipeline.predict(X_fold_validation)

                    feature_count = len(
                        pipeline.named_steps[
                            "preprocessor"
                        ].get_feature_names_out()
                    )

                    metrics = RegressionMetrics.calculate(
                        y_fold_validation,
                        predictions,
                        feature_count=feature_count
                    )

                    model_fold_records.append({
                        "model_name": model_name,
                        "fold": fold_number,
                        **metrics
                    })

                fold_records.extend(model_fold_records)

            except Exception as error:
                failed_models.append(model_name)
                errors[model_name] = (
                    f"{type(error).__name__}: {error}"
                )

        if not fold_records:
            raise RuntimeError(
                "Semua model gagal dalam Cross Validation. "
                f"Detail error: {errors}"
            )

        fold_table = pd.DataFrame(fold_records)

        metric_columns = [
            "mae",
            "mse",
            "rmse",
            "r2",
            "mape"
        ]

        summary_records = []

        for model_name, group in fold_table.groupby("model_name"):
            record = {"model_name": model_name}

            for metric in metric_columns:
                values = pd.to_numeric(
                    group[metric],
                    errors="coerce"
                ).dropna()

                record[f"mean_{metric}"] = (
                    float(values.mean()) if len(values) else None
                )

                record[f"std_{metric}"] = (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else 0.0 if len(values) == 1
                    else None
                )

            record["fold_count"] = len(group)
            summary_records.append(record)

        summary_table = pd.DataFrame(summary_records)

        summary_table = summary_table.sort_values(
            by="mean_rmse",
            ascending=True
        ).reset_index(drop=True)

        best_model_name = summary_table.iloc[0]["model_name"]

        return CrossValidationResult(
            fold_results=fold_table,
            summary_table=summary_table,
            best_model_name=best_model_name,
            failed_models=failed_models,
            errors=errors,
            n_splits=self.n_splits
        )
