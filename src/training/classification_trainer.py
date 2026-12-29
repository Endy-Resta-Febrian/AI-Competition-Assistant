from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.dataset.readiness_guard import UniversalReadinessGuard


def numeric_column(values):
    """A column as numbers; ordered categories become their rank.

    Text that is not a number is refused: turning it into missing values
    would silently remove the column from the model.
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        if not values.dtype.ordered:
            raise ValueError(
                f"Kolom '{values.name}' kategorikal tanpa urutan; "
                "deklarasikan sebagai categorical."
            )
        codes = values.cat.codes.astype(float)
        return codes.where(codes >= 0)

    numbers = pd.to_numeric(values, errors="coerce")
    lost = values.notna() & numbers.isna()
    if lost.any():
        raise ValueError(
            f"Kolom '{values.name}' berisi teks yang bukan angka: "
            f"{values[lost].unique()[:5].tolist()}"
        )
    return numbers.replace([np.inf, -np.inf], np.nan)


@dataclass
class ClassificationTrainingResult:
    models: dict
    model_names: list
    training_samples: int
    feature_count: int
    positive_label: object = 1
    classes: list = field(default_factory=list)
    model_input_types: dict = field(default_factory=dict)
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)


class ClassificationTrainer:

    def __init__(self, random_state=42, positive_label=1):
        self.random_state = random_state
        self.positive_label = positive_label

    def _build_models(self, n_classes=2):
        return {
            "logistic_regression": LogisticRegression(
                solver="lbfgs",
                max_iter=500,
                random_state=self.random_state,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=50,
                max_depth=12,
                min_samples_leaf=10,
                max_features="sqrt",
                n_jobs=2,
                random_state=self.random_state,
            ),
            "lightgbm": LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=8,
                num_leaves=31,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,       # without it LightGBM ignores subsample
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=self.random_state,
                n_jobs=2,
                verbosity=-1,
            ),
            "catboost": CatBoostClassifier(
                iterations=100,
                depth=6,
                learning_rate=0.05,
                loss_function=(
                    "Logloss" if n_classes == 2 else "MultiClass"
                ),
                eval_metric=(
                    "PRAUC" if n_classes == 2 else "MultiClass"
                ),
                random_seed=self.random_state,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
            ),
        }

    @staticmethod
    def _prepare_catboost_data(X, categorical_features):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "CatBoost membutuhkan DataFrame mentah."
            )

        result = X.copy()

        missing_columns = [
            column for column in categorical_features
            if column not in result.columns
        ]

        if missing_columns:
            raise ValueError(
                "Kolom kategorikal tidak ditemukan: "
                f"{missing_columns}"
            )

        for column in categorical_features:
            result[column] = (
                result[column]
                .astype("string")
                .fillna("__missing__")
                .astype(str)
            )

        for column in result.columns:
            if column not in categorical_features:
                result[column] = numeric_column(result[column])

        return result

    def train(self, preprocessing_result):

        required_attributes = ["X_train", "y_train"]

        for attribute in required_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    "Input bukan hasil preprocessing klasifikasi yang valid. "
                    f"Atribut '{attribute}' tidak ditemukan."
                )

        X_train = preprocessing_result.X_train
        y_train = preprocessing_result.y_train

        if X_train is None or y_train is None:
            raise ValueError("Data training tidak boleh None.")

        if not hasattr(X_train, "shape"):
            raise TypeError("X_train harus memiliki atribut shape.")

        y_array = np.asarray(y_train)

        if y_array.ndim != 1:
            raise ValueError("Target training harus satu dimensi.")

        if X_train.shape[0] == 0 or len(y_array) == 0:
            raise ValueError("Data training tidak boleh kosong.")

        if X_train.shape[0] != len(y_array):
            raise ValueError(
                "Jumlah baris fitur dan target tidak sama."
            )

        if X_train.shape[1] == 0:
            raise ValueError("Data training tidak memiliki fitur.")

        if pd.isna(y_array).any():
            raise ValueError("Target training mengandung missing value.")

        try:
            classes = np.unique(y_array)
        except TypeError as exc:
            raise ValueError(
                "Kelas target harus dapat dibandingkan."
            ) from exc

        if len(classes) < 2:
            raise ValueError(
                "Klasifikasi membutuhkan minimal dua kelas."
            )

        is_binary = len(classes) == 2

        if is_binary and not np.any(classes == self.positive_label):
            raise ValueError(
                "positive_label tidak ditemukan pada target training."
            )

        required_readiness = (
            "X_train_raw",
            "readiness_certificate",
        )

        for attribute in required_readiness:
            if not hasattr(preprocessing_result, attribute):
                raise ValueError(
                    "Training diblokir: preprocessing result tidak "
                    f"memiliki bukti readiness {attribute}."
                )

        X_train_raw = preprocessing_result.X_train_raw

        if X_train_raw is None:
            raise ValueError("X_train_raw tidak boleh None.")

        UniversalReadinessGuard(
            preprocessing_result.readiness_certificate
        ).fit(X_train_raw, y_array)

        models = self._build_models(n_classes=len(classes))

        raw_attributes = [
            "X_train_raw",
            "categorical_features",
        ]

        for attribute in raw_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    "Preprocessing result tidak memiliki atribut "
                    f"'{attribute}' yang dibutuhkan CatBoost."
                )

        X_train_raw = preprocessing_result.X_train_raw
        categorical_features = list(
            preprocessing_result.categorical_features
        )

        if X_train_raw is None:
            raise ValueError("X_train_raw tidak boleh None.")

        if len(X_train_raw) != len(y_array):
            raise ValueError(
                "Jumlah baris X_train_raw dan target tidak sama."
            )

        X_train_catboost = self._prepare_catboost_data(
            X_train_raw,
            categorical_features,
        )

        trained_models = {}
        model_input_types = {}
        failed_models = []
        errors = {}

        for model_name, model in models.items():
            try:
                if model_name == "catboost":
                    model.fit(
                        X_train_catboost,
                        y_array,
                        cat_features=categorical_features,
                    )
                    model_input_types[model_name] = "raw"
                else:
                    model.fit(X_train, y_array)
                    model_input_types[model_name] = "processed"

                if not hasattr(model, "predict_proba"):
                    raise TypeError(
                        "Model harus mendukung predict_proba()."
                    )

                if not hasattr(model, "classes_"):
                    raise TypeError(
                        "Model tidak memiliki atribut classes_."
                    )

                model_classes = np.asarray(model.classes_)

                if not np.array_equal(model_classes, classes):
                    raise ValueError(
                        "Kelas model tidak sesuai dengan target training."
                    )

                if is_binary and not np.any(
                    model_classes == self.positive_label
                ):
                    raise ValueError(
                        "Model tidak mengenali positive_label."
                    )

                trained_models[model_name] = model

            except Exception as error:
                failed_models.append(model_name)
                errors[model_name] = (
                    f"{type(error).__name__}: {error}"
                )

        if not trained_models:
            raise RuntimeError(
                "Semua model klasifikasi gagal dilatih. "
                f"Detail error: {errors}"
            )

        return ClassificationTrainingResult(
            models=trained_models,
            model_names=list(trained_models.keys()),
            training_samples=X_train.shape[0],
            feature_count=X_train.shape[1],
            positive_label=self.positive_label,
            classes=classes.tolist(),
            model_input_types=model_input_types,
            failed_models=failed_models,
            errors=errors,
        )
