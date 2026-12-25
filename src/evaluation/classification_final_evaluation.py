from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.evaluation.classification_metrics import ClassificationMetrics
from src.evaluation.multiclass_metrics import MulticlassMetrics
from src.evaluation.classification_model_comparison import (
    ClassificationTrainerInput,
)
from src.cleaning.classification_preprocessing import (
    ClassificationPreprocessor,
)
from src.dataset.readiness_guard import UniversalReadinessGuard


@dataclass
class ClassificationFinalEvaluationResult:
    selected_model_name: str
    model: object
    pipeline: object
    model_input_type: str
    metrics: dict
    probabilities: pd.Series | pd.DataFrame    # one column per class for multiclass
    training_samples: int
    holdout_samples: int
    feature_count: int
    positive_label: object
    classes: list
    categorical_features: list


class ClassificationFinalEvaluator:

    def __init__(
        self,
        audit_fraction=0.05,
        preprocessor=None,
    ):
        if (
            isinstance(audit_fraction, bool)
            or not isinstance(audit_fraction, (int, float))
            or not 0 < audit_fraction <= 1
        ):
            raise ValueError(
                "audit_fraction harus lebih besar dari 0 "
                "dan maksimal 1."
            )

        self.audit_fraction = float(audit_fraction)

        self.preprocessor = (
            preprocessor
            if preprocessor is not None
            else ClassificationPreprocessor()
        )

    @staticmethod
    def _validate_partition(X, y, partition_name):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"X_{partition_name} harus berupa DataFrame."
            )

        if X.empty:
            raise ValueError(
                f"X_{partition_name} tidak boleh kosong."
            )

        if X.columns.has_duplicates:
            raise ValueError(
                f"X_{partition_name} memiliki kolom duplikat."
            )

        if not X.index.is_unique:
            raise ValueError(
                f"Index X_{partition_name} harus unik."
            )

        if isinstance(y, pd.Series):
            if not X.index.equals(y.index):
                raise ValueError(
                    f"Index X_{partition_name} dan "
                    f"y_{partition_name} tidak cocok."
                )
            values = y.to_numpy()
        else:
            values = np.asarray(y)

        if values.ndim != 1:
            raise ValueError(
                f"y_{partition_name} harus satu dimensi."
            )

        if len(X) != len(values):
            raise ValueError(
                f"Jumlah baris X_{partition_name} dan "
                f"y_{partition_name} tidak sama."
            )

        try:
            if np.asarray(pd.isna(values)).any():
                raise ValueError(
                    f"y_{partition_name} mengandung missing value."
                )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Target {partition_name} tidak valid."
            ) from exc

        return values

    @staticmethod
    def _validate_binary_classes(y, partition_name):
        try:
            classes = np.unique(y)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Kelas target {partition_name} tidak valid."
            ) from exc

        if len(classes) != 2:
            raise ValueError(
                f"Target {partition_name} harus memiliki "
                "tepat dua kelas."
            )

        return classes

    @staticmethod
    def _validate_multiclass_classes(y, partition_name):
        try:
            classes = np.unique(y)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Kelas target {partition_name} tidak valid."
            ) from exc

        if len(classes) < 3:
            raise ValueError(
                f"Target {partition_name} harus memiliki "
                "minimal tiga kelas."
            )

        return classes

    def _validate_audit_fraction(self, selection_result):
        value = getattr(selection_result, "audit_fraction", None)

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            )
            or not np.isfinite(value)
            or not 0 < value <= 1
            or not np.isclose(float(value), self.audit_fraction)
        ):
            raise ValueError(
                "Audit fraction evaluator tidak sesuai "
                "dengan hasil seleksi model."
            )

    def evaluate(
        self,
        selection_result,
        training_result,
        preprocessing_result,
    ):
        task_type = getattr(selection_result, "task_type", None)

        if task_type not in {"binary", "multiclass"}:
            raise ValueError(
                "Final evaluator hanya mendukung klasifikasi "
                "biner dan multikelas."
            )

        multiclass = task_type == "multiclass"

        selected_model_name = getattr(
            selection_result,
            "selected_model_name",
            None,
        )

        if not selected_model_name:
            raise ValueError(
                "Nama model terpilih tidak tersedia."
            )

        if not multiclass:
            self._validate_audit_fraction(selection_result)

        required_training_attributes = [
            "models",
            "model_input_types",
            "positive_label",
        ]

        for attribute in required_training_attributes:
            if not hasattr(training_result, attribute):
                raise TypeError(
                    f"Training result tidak memiliki atribut "
                    f"'{attribute}'."
                )

        required_data_attributes = [
            "X_train_raw",
            "X_validation_raw",
            "X_test_raw",
            "y_train",
            "y_validation",
            "y_test",
            "numeric_features",
            "categorical_features",
            "ordinal_features",
            "readiness_certificate",
        ]

        for attribute in required_data_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    f"Preprocessing result tidak memiliki atribut "
                    f"'{attribute}'."
                )

        X_train = preprocessing_result.X_train_raw
        X_validation = preprocessing_result.X_validation_raw
        X_holdout = preprocessing_result.X_test_raw

        y_train = self._validate_partition(
            X_train,
            preprocessing_result.y_train,
            "train",
        )

        y_validation = self._validate_partition(
            X_validation,
            preprocessing_result.y_validation,
            "validation",
        )

        y_holdout = self._validate_partition(
            X_holdout,
            preprocessing_result.y_test,
            "holdout",
        )

        if list(X_train.columns) != list(X_validation.columns):
            raise ValueError(
                "Kolom train dan validation tidak cocok."
            )

        if list(X_train.columns) != list(X_holdout.columns):
            raise ValueError(
                "Kolom train dan holdout tidak cocok."
            )

        if len(X_train.index.intersection(X_validation.index)):
            raise ValueError(
                "Train dan validation memiliki index yang tumpang tindih."
            )

        if len(X_train.index.intersection(X_holdout.index)):
            raise ValueError(
                "Train dan holdout memiliki index yang tumpang tindih."
            )

        if len(X_validation.index.intersection(X_holdout.index)):
            raise ValueError(
                "Validation dan holdout memiliki index yang tumpang tindih."
            )

        y_train_validation = np.concatenate(
            [y_train, y_validation]
        )

        validate_classes = (
            self._validate_multiclass_classes
            if multiclass
            else self._validate_binary_classes
        )

        expected_classes = validate_classes(
            y_train_validation,
            "train + validation",
        )

        holdout_classes = validate_classes(
            y_holdout,
            "holdout",
        )

        if not np.array_equal(expected_classes, holdout_classes):
            raise ValueError(
                "Kelas target holdout tidak sesuai "
                "dengan kelas train dan validation."
            )

        positive_label = (
            None if multiclass else training_result.positive_label
        )

        if not multiclass and not np.any(expected_classes == positive_label):
            raise ValueError(
                "positive_label tidak ditemukan dalam target training."
            )

        models = training_result.models
        model_input_types = training_result.model_input_types

        if not isinstance(models, dict):
            raise TypeError(
                "training_result.models harus berupa dictionary."
            )

        if not isinstance(model_input_types, dict):
            raise TypeError(
                "training_result.model_input_types harus berupa dictionary."
            )

        if selected_model_name not in models:
            raise ValueError(
                f"Model terpilih '{selected_model_name}' "
                "tidak ditemukan."
            )

        input_type = model_input_types.get(selected_model_name)

        if input_type not in {"raw", "processed"}:
            raise ValueError(
                f"Jenis input model tidak dikenal: {input_type}"
            )

        selected_estimator = models[selected_model_name]

        if not hasattr(selected_estimator, "classes_"):
            raise ValueError(
                "Estimator terpilih tidak memiliki classes_."
            )

        if not np.array_equal(
            np.asarray(selected_estimator.classes_),
            expected_classes,
        ):
            raise ValueError(
                "Kelas estimator tidak sesuai dengan target training."
            )

        if not hasattr(selected_estimator, "predict_proba"):
            raise TypeError(
                "Estimator harus mendukung predict_proba()."
            )

        try:
            fresh_estimator = clone(selected_estimator)
        except Exception as exc:
            raise TypeError(
                "Model terpilih tidak dapat di-clone."
            ) from exc

        X_train_validation = pd.concat(
            [X_train, X_validation],
            axis=0,
        )

        categorical_features = list(
            preprocessing_result.categorical_features
        )

        numeric_features = list(
            preprocessing_result.numeric_features
        )

        ordinal_features = list(
            preprocessing_result.ordinal_features
        )

        readiness_certificate = (
            preprocessing_result.readiness_certificate
        )

        if not isinstance(readiness_certificate, dict):
            raise ValueError(
                "Final evaluation diblokir: readiness certificate tidak tersedia atau tidak valid."
            )

        if (
            readiness_certificate.get("status") != "READY"
            or readiness_certificate.get("ready") is not True
        ):
            raise ValueError(
                "Final evaluation diblokir: dataset belum READY."
            )

        certificate_roles = readiness_certificate.get(
            "feature_roles"
        )
        if not isinstance(certificate_roles, dict):
            raise ValueError(
                "Certificate tidak memiliki feature_roles."
            )

        certified_categorical = certificate_roles.get(
            "categorical"
        )
        certified_numeric = certificate_roles.get("numerical")
        certified_ordinal = certificate_roles.get("ordinal")

        if not all(
            isinstance(columns, list)
            for columns in (
                certified_categorical,
                certified_numeric,
                certified_ordinal,
            )
        ):
            raise ValueError(
                "Certificate memiliki daftar feature role yang tidak valid."
            )

        # Numeric ordinal columns share the numeric preprocessing branch, so
        # the preprocessor lists them under both numeric and ordinal.
        expected_numeric = set(certified_numeric) | (
            set(certified_ordinal) & set(numeric_features)
        )

        if (
            set(categorical_features) != set(certified_categorical)
            or set(numeric_features) != expected_numeric
            or set(ordinal_features) != set(certified_ordinal)
        ):
            raise ValueError(
                "Feature roles hasil preprocessing berbeda dari readiness certificate."
            )

        all_roles = (
            certified_categorical
            + certified_numeric
            + certified_ordinal
        )
        if (
            len(all_roles) != len(set(all_roles))
            or set(all_roles) != set(X_train.columns)
        ):
            raise ValueError(
                "Feature roles tidak mencakup seluruh kolom input secara konsisten."
            )

        # Wajib dijalankan sebelum refit pada jalur raw maupun processed.
        UniversalReadinessGuard(readiness_certificate).fit(
            X_train_validation,
            y_train_validation,
        )

        pipeline = None

        if input_type == "processed":
            target_column = "__final_evaluation_target__"

            while target_column in X_train_validation.columns:
                target_column += "_"

            combined_df = X_train_validation.copy()
            combined_df[target_column] = y_train_validation

            pipeline = self.preprocessor.build_pipeline(
                combined_df,
                target_column,
                fresh_estimator,
                readiness_certificate=readiness_certificate,
                allow_target_alias=True,
            )

            pipeline.fit(
                X_train_validation,
                y_train_validation,
            )

            model = pipeline

            X_holdout_input = X_holdout

            feature_count = len(
                pipeline.named_steps[
                    "preprocessor"
                ].get_feature_names_out()
            )

        else:
            X_train_validation_raw = (
                ClassificationTrainerInput.prepare_raw(
                    X_train_validation,
                    categorical_features,
                )
            )

            X_holdout_input = (
                ClassificationTrainerInput.prepare_raw(
                    X_holdout,
                    categorical_features,
                )
            )

            fresh_estimator.fit(
                X_train_validation_raw,
                y_train_validation,
                cat_features=categorical_features,
            )

            model = fresh_estimator
            feature_count = len(X_train_validation.columns)

        fitted_classes = np.asarray(model.classes_)

        if not np.array_equal(fitted_classes, expected_classes):
            raise ValueError(
                "Kelas model final berubah setelah fitting."
            )

        positive_indices = np.flatnonzero(
            fitted_classes == positive_label
        )

        if not multiclass and len(positive_indices) != 1:
            raise ValueError(
                "Posisi positive_label dalam classes_ tidak valid."
            )

        probability_matrix = np.asarray(
            model.predict_proba(X_holdout_input),
            dtype=float,
        )

        if probability_matrix.ndim != 2:
            raise ValueError(
                "predict_proba harus menghasilkan matriks dua dimensi."
            )

        if probability_matrix.shape != (
            len(X_holdout),
            len(fitted_classes),
        ):
            raise ValueError(
                "Dimensi hasil predict_proba tidak sesuai."
            )

        if not np.isfinite(probability_matrix).all():
            raise ValueError(
                "Prediksi probabilitas mengandung nilai non-finite."
            )

        if (
            (probability_matrix < 0).any()
            or (probability_matrix > 1).any()
        ):
            raise ValueError(
                "Prediksi probabilitas harus berada pada rentang 0-1."
            )

        if not np.allclose(
            probability_matrix.sum(axis=1),
            1.0,
            atol=1e-6,
        ):
            raise ValueError(
                "Jumlah probabilitas setiap baris harus sama dengan 1."
            )

        if multiclass:
            metrics = MulticlassMetrics.calculate(
                y_holdout,
                probability_matrix,
                labels=fitted_classes.tolist(),
            )

            probabilities = pd.DataFrame(
                probability_matrix,
                index=X_holdout.index,
                columns=fitted_classes.tolist(),
            )

        else:
            positive_probabilities = probability_matrix[
                :,
                positive_indices[0],
            ]

            metrics = ClassificationMetrics.calculate(
                y_holdout,
                positive_probabilities,
                audit_fraction=self.audit_fraction,
                positive_label=positive_label,
            )

            probabilities = pd.Series(
                positive_probabilities,
                index=X_holdout.index,
                name="fraud_probability",
            )

        return ClassificationFinalEvaluationResult(
            selected_model_name=selected_model_name,
            model=model,
            pipeline=pipeline,
            model_input_type=input_type,
            metrics=metrics,
            probabilities=probabilities,
            training_samples=len(X_train_validation),
            holdout_samples=len(X_holdout),
            feature_count=feature_count,
            positive_label=positive_label,
            classes=fitted_classes.tolist(),
            categorical_features=categorical_features,
        )
