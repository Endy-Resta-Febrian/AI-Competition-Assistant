from dataclasses import dataclass, field

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from src.dataset.readiness_guard import UniversalReadinessGuard


@dataclass
class RegressionTrainingResult:
    models: dict
    model_names: list
    training_samples: int
    feature_count: int
    failed_models: list = field(default_factory=list)
    errors: dict = field(default_factory=dict)


class RegressionTrainer:

    def __init__(self, random_state=42):
        self.random_state = random_state

    def _build_models(self):
        return {
            "linear_regression": LinearRegression(),

            "ridge": Ridge(
                alpha=1.0
            ),

            "random_forest": RandomForestRegressor(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            ),

            "extra_trees": ExtraTreesRegressor(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
        }

    def train(self, preprocessing_result):

        required_attributes = [
            "X_train",
            "y_train"
        ]

        for attribute in required_attributes:
            if not hasattr(preprocessing_result, attribute):
                raise TypeError(
                    "Input bukan hasil preprocessing yang valid. "
                    f"Atribut '{attribute}' tidak ditemukan."
                )

        X_train = preprocessing_result.X_train
        y_train = preprocessing_result.y_train

        if X_train is None or y_train is None:
            raise ValueError(
                "Data training tidak boleh None."
            )

        if X_train.shape[0] == 0:
            raise ValueError(
                "Data training tidak boleh kosong."
            )

        if X_train.shape[0] != len(y_train):
            raise ValueError(
                "Jumlah baris fitur dan target tidak sama."
            )

        if X_train.shape[1] == 0:
            raise ValueError(
                "Data training tidak memiliki fitur."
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
        ).fit(X_train_raw, y_train)

        models = self._build_models()

        trained_models = {}
        failed_models = []
        errors = {}

        for model_name, model in models.items():
            try:
                model.fit(X_train, y_train)
                trained_models[model_name] = model

            except Exception as error:
                failed_models.append(model_name)
                errors[model_name] = (
                    f"{type(error).__name__}: {error}"
                )

        if not trained_models:
            raise RuntimeError(
                "Semua model regresi gagal dilatih. "
                f"Detail error: {errors}"
            )

        return RegressionTrainingResult(
            models=trained_models,
            model_names=list(trained_models.keys()),
            training_samples=X_train.shape[0],
            feature_count=X_train.shape[1],
            failed_models=failed_models,
            errors=errors
        )
