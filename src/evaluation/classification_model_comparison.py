from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import ClassificationMetrics
from src.evaluation.multiclass_metrics import MulticlassMetrics


@dataclass
class ClassificationModelComparisonResult:
    comparison_table: pd.DataFrame
    best_model_name: str
    best_model_metrics: dict
    evaluated_models: list
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)
    task_type: str = "binary"


class ClassificationModelComparison:

    def __init__(self, audit_fraction=0.05):
        if (
            isinstance(audit_fraction, bool)
            or not isinstance(audit_fraction, (int, float))
            or not 0 < audit_fraction <= 1
        ):
            raise ValueError(
                "audit_fraction must be greater than 0 and at most 1."
            )

        self.audit_fraction = audit_fraction

    @staticmethod
    def _validate_probability_matrix(probabilities, rows, classes):
        if probabilities.ndim != 2:
            raise ValueError(
                "predict_proba() harus menghasilkan "
                "matriks probabilitas dua dimensi."
            )

        if probabilities.shape[0] != rows:
            raise ValueError(
                "Jumlah baris probabilitas tidak sama "
                "dengan jumlah validation target."
            )

        if probabilities.shape[1] != len(classes):
            raise ValueError(
                "Jumlah kolom probabilitas tidak sesuai "
                "dengan jumlah kelas model."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Probabilitas model mengandung nilai non-finite."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                "Probabilitas model harus berada pada rentang 0-1."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                "Setiap baris probabilitas harus berjumlah 1."
            )

    @staticmethod
    def _classes_match(model_classes, training_classes):
        try:
            return (
                len(model_classes) == len(training_classes)
                and len(set(model_classes.tolist()))
                == len(model_classes)
                and set(model_classes.tolist())
                == set(training_classes.tolist())
            )
        except TypeError:
            return False

    def compare(self, training_result, preprocessing_result):

        if not hasattr(training_result, "models"):
            raise TypeError(
                "Training result tidak memiliki atribut models."
            )

        required_attributes = [
            "X_validation",
            "y_validation",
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

        if not hasattr(X_validation, "shape"):
            raise TypeError(
                "X_validation harus memiliki atribut shape."
            )

        if X_validation.ndim != 2:
            raise ValueError(
                "X_validation harus berupa matriks dua dimensi."
            )

        if X_validation.shape[0] == 0:
            raise ValueError(
                "Validation data tidak boleh kosong."
            )

        y_array = np.asarray(y_validation)

        if y_array.ndim != 1:
            raise ValueError(
                "Validation target harus satu dimensi."
            )

        if len(y_array) == 0:
            raise ValueError(
                "Validation target tidak boleh kosong."
            )

        if pd.isna(y_array).any():
            raise ValueError(
                "Validation target mengandung missing value."
            )

        if X_validation.shape[0] != len(y_array):
            raise ValueError(
                "Jumlah baris validation features dan target tidak sama."
            )

        if X_validation.shape[1] == 0:
            raise ValueError(
                "Validation data tidak memiliki fitur."
            )

        models = training_result.models

        if not isinstance(models, dict) or not models:
            raise ValueError(
                "Tidak ada model terlatih untuk dibandingkan."
            )

        training_classes = getattr(
            training_result,
            "classes",
            None,
        )

        if training_classes is None or len(training_classes) == 0:
            training_classes = np.unique(y_array).tolist()

        training_classes = np.asarray(training_classes)

        if training_classes.ndim != 1 or len(training_classes) < 2:
            raise ValueError(
                "Training result harus memiliki minimal dua kelas."
            )

        if len(set(training_classes.tolist())) != len(training_classes):
            raise ValueError(
                "Training classes harus unik."
            )

        task_type = (
            "binary"
            if len(training_classes) == 2
            else "multiclass"
        )

        try:
            if not all(
                value in training_classes
                for value in np.unique(y_array)
            ):
                raise ValueError(
                    "Validation target memiliki kelas "
                    "yang tidak ditemukan pada training."
                )
        except TypeError as exc:
            raise ValueError(
                "Kelas target tidak kompatibel dengan training classes."
            ) from exc

        model_input_types = getattr(
            training_result,
            "model_input_types",
            {},
        )

        positive_label = getattr(
            training_result,
            "positive_label",
            1,
        )

        if task_type == "binary" and positive_label not in training_classes:
            raise ValueError(
                "positive_label tidak ditemukan pada training classes."
            )

        comparison_rows = []
        evaluated_models = []
        failed_models = []
        errors = {}

        for model_name, model in models.items():
            try:
                if not hasattr(model, "predict_proba"):
                    raise TypeError(
                        "Model harus mendukung predict_proba()."
                    )

                input_type = model_input_types.get(
                    model_name,
                    "processed",
                )

                if input_type == "raw":
                    if not hasattr(
                        preprocessing_result,
                        "X_validation_raw",
                    ):
                        raise TypeError(
                            "X_validation_raw tidak tersedia."
                        )

                    X_model = ClassificationTrainerInput.prepare_raw(
                        preprocessing_result.X_validation_raw,
                        getattr(
                            preprocessing_result,
                            "categorical_features",
                            [],
                        ),
                    )

                elif input_type == "processed":
                    X_model = X_validation

                else:
                    raise ValueError(
                        f"Jenis input model tidak dikenal: {input_type}"
                    )

                probabilities = np.asarray(
                    model.predict_proba(X_model),
                    dtype=float,
                )

                if not hasattr(model, "classes_"):
                    raise TypeError(
                        "Model tidak memiliki atribut classes_."
                    )

                model_classes = np.asarray(model.classes_)

                if model_classes.ndim != 1 or len(model_classes) < 2:
                    raise ValueError(
                        "Atribut classes_ model tidak valid."
                    )

                if not self._classes_match(
                    model_classes,
                    training_classes,
                ):
                    raise ValueError(
                        "Kelas model tidak sesuai dengan "
                        "training classes."
                    )

                self._validate_probability_matrix(
                    probabilities,
                    len(y_array),
                    model_classes,
                )

                if task_type == "binary":
                    positive_indices = np.flatnonzero(
                        model_classes == positive_label
                    )

                    if len(positive_indices) != 1:
                        raise ValueError(
                            "positive_label tidak ditemukan secara unik "
                            "pada classes_ model."
                        )

                    positive_probabilities = probabilities[
                        :, int(positive_indices[0])
                    ]

                    metrics = ClassificationMetrics.calculate(
                        y_true=y_array,
                        y_prob=positive_probabilities,
                        audit_fraction=self.audit_fraction,
                        positive_label=positive_label,
                    )

                else:
                    metrics = MulticlassMetrics.calculate(
                        y_true=y_array,
                        y_prob=probabilities,
                        labels=model_classes.tolist(),
                    )

                comparison_rows.append({
                    "model_name": model_name,
                    **metrics,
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

        if task_type == "binary":
            comparison_table = comparison_table.sort_values(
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
            )

        else:
            comparison_table = comparison_table.sort_values(
                by=[
                    "macro_f1",
                    "weighted_f1",
                    "log_loss",
                ],
                ascending=[
                    False,
                    False,
                    True,
                ],
                kind="mergesort",
            )

        comparison_table = comparison_table.reset_index(drop=True)

        best_model_name = comparison_table.iloc[0]["model_name"]

        best_model_metrics = (
            comparison_table.iloc[0]
            .drop("model_name")
            .to_dict()
        )

        return ClassificationModelComparisonResult(
            comparison_table=comparison_table,
            best_model_name=best_model_name,
            best_model_metrics=best_model_metrics,
            evaluated_models=evaluated_models,
            failed_models=failed_models,
            errors=errors,
            task_type=task_type,
        )


class ClassificationTrainerInput:

    @staticmethod
    def prepare_raw(X, categorical_features):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Raw model input harus berupa DataFrame."
            )

        result = X.copy()

        for column in categorical_features:
            if column not in result.columns:
                raise ValueError(
                    f"Kolom kategorikal tidak ditemukan: {column}"
                )

            result[column] = (
                result[column]
                .astype("string")
                .fillna("__missing__")
                .astype(str)
            )

        for column in result.columns:
            if column not in categorical_features:
                result[column] = pd.to_numeric(
                    result[column],
                    errors="coerce",
                )
                result[column] = result[column].replace(
                    [np.inf, -np.inf],
                    np.nan,
                )

        return result
