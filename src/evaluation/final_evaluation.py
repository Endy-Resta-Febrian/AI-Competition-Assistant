from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.cleaning.preprocessing import RegressionPreprocessor
from src.evaluation.regression_metrics import RegressionMetrics


@dataclass
class FinalEvaluationResult:
    selected_model_name: str
    pipeline: object
    metrics: dict
    predictions: pd.Series
    training_samples: int
    test_samples: int
    feature_count: int


class RegressionFinalEvaluator:

    def __init__(self, preprocessor=None):
        self.preprocessor = (
            preprocessor
            if preprocessor is not None
            else RegressionPreprocessor()
        )

    @staticmethod
    def _validate_partition(X, y, partition_name):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"X_{partition_name} harus berupa pandas DataFrame."
            )

        if X.empty:
            raise ValueError(
                f"X_{partition_name} tidak boleh kosong."
            )

        if X.columns.has_duplicates:
            raise ValueError(
                f"X_{partition_name} memiliki nama kolom duplikat."
            )

        if isinstance(y, pd.Series):
            if not X.index.equals(y.index):
                raise ValueError(
                    f"Index X_{partition_name} dan y_{partition_name} "
                    "tidak cocok."
                )
            values = y.to_numpy()
        else:
            values = np.asarray(y)

        if values.ndim != 1:
            raise ValueError(
                f"y_{partition_name} harus berupa array satu dimensi."
            )

        if len(X) != len(values):
            raise ValueError(
                f"Jumlah baris X_{partition_name} dan "
                f"y_{partition_name} tidak sama."
            )

        try:
            values = pd.to_numeric(
                pd.Series(values),
                errors="raise",
            ).to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"y_{partition_name} harus berisi nilai numerik."
            ) from exc

        if not np.isfinite(values).all():
            raise ValueError(
                f"y_{partition_name} mengandung nilai non-finite."
            )

        return values

    def evaluate(self, selection_result, preprocessing_result):
        selection_attributes = [
            "selected_model_name",
            "training_result",
        ]

        for attribute in selection_attributes:
            if not hasattr(selection_result, attribute):
                raise TypeError(
                    f"Selection result tidak memiliki atribut "
                    f"'{attribute}'."
                )

        partition_attributes = [
            "X_train_raw",
            "X_validation_raw",
            "X_test_raw",
            "y_train",
            "y_validation",
            "y_test",
            "readiness_certificate",
        ]

        for attribute in partition_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    f"Preprocessing result tidak memiliki atribut "
                    f"'{attribute}'."
                )

        if preprocessing_result.readiness_certificate is None:
            raise ValueError(
                "Final evaluation diblokir: readiness certificate tidak tersedia."
            )

        X_train = preprocessing_result.X_train_raw
        X_validation = preprocessing_result.X_validation_raw
        X_test = preprocessing_result.X_test_raw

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
        y_test = self._validate_partition(
            X_test,
            preprocessing_result.y_test,
            "test",
        )

        partitions = {
            "train": X_train,
            "validation": X_validation,
            "test": X_test,
        }

        for name, partition in partitions.items():
            if not partition.index.is_unique:
                raise ValueError(
                    f"Index partisi {name} harus unik."
                )

        partition_names = list(partitions)
        for i, first_name in enumerate(partition_names):
            for second_name in partition_names[i + 1:]:
                overlap = partitions[first_name].index.intersection(
                    partitions[second_name].index
                )
                if len(overlap):
                    raise ValueError(
                        f"Partisi {first_name} dan {second_name} "
                        "memiliki index yang tumpang tindih."
                    )

        if list(X_train.columns) != list(X_validation.columns):
            raise ValueError(
                "Kolom train dan validation tidak cocok."
            )

        if list(X_train.columns) != list(X_test.columns):
            raise ValueError(
                "Kolom train dan test tidak cocok."
            )

        selected_model_name = selection_result.selected_model_name
        models = getattr(
            selection_result.training_result,
            "models",
            None,
        )

        if not isinstance(models, dict):
            raise TypeError(
                "Training result harus memiliki dictionary models."
            )

        if selected_model_name not in models:
            raise ValueError(
                f"Model terpilih '{selected_model_name}' "
                "tidak ditemukan dalam training result."
            )

        selected_estimator = models[selected_model_name]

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

        y_train_validation = np.concatenate(
            [y_train, y_validation]
        )

        combined_df = X_train_validation.copy()

        target_column = "__final_evaluation_target__"
        while target_column in combined_df.columns:
            target_column += "_"

        combined_df[target_column] = y_train_validation

        pipeline = self.preprocessor.build_pipeline(
            combined_df,
            target_column,
            fresh_estimator,
            readiness_certificate=(
                preprocessing_result.readiness_certificate
            ),
            allow_target_alias=True,
        )

        pipeline.fit(
            X_train_validation,
            y_train_validation,
        )

        predictions_array = pipeline.predict(X_test)

        if not np.isfinite(predictions_array).all():
            raise ValueError(
                "Prediksi test mengandung nilai non-finite."
            )

        feature_count = len(
            pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()
        )

        metrics = RegressionMetrics.calculate(
            y_test,
            predictions_array,
            feature_count=feature_count,
        )

        predictions = pd.Series(
            predictions_array,
            index=X_test.index,
            name="prediction",
        )

        return FinalEvaluationResult(
            selected_model_name=selected_model_name,
            pipeline=pipeline,
            metrics=metrics,
            predictions=predictions,
            training_samples=len(X_train_validation),
            test_samples=len(X_test),
            feature_count=feature_count,
        )
