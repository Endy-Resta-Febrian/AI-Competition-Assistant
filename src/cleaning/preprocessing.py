from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.dataset.readiness_guard import UniversalReadinessGuard
from src.dataset.readiness_integration import (
    create_readiness_certificate,
    resolve_readiness_certificate,
)


def _replace_numeric_infinities(X):
    if not isinstance(X, pd.DataFrame):
        return X

    result = X.copy()
    numeric_columns = result.select_dtypes(
        include=["number"]
    ).columns

    result[numeric_columns] = result[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result


@dataclass
class PreprocessingResult:
    X_train: object
    X_validation: object
    X_test: object
    X_train_raw: pd.DataFrame
    X_validation_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    feature_names: list
    numeric_features: list
    categorical_features: list
    dropped_target_rows: int
    ordinal_features: list
    readiness_certificate: dict


class RegressionPreprocessor:

    def __init__(
        self,
        train_size=0.70,
        validation_size=0.15,
        test_size=0.15,
        random_state=42,
        scale_numeric=True
    ):
        sizes = [train_size, validation_size, test_size]

        if any(size <= 0 or size >= 1 for size in sizes):
            raise ValueError(
                "Setiap rasio harus lebih besar dari 0 dan kurang dari 1."
            )

        if not np.isclose(sum(sizes), 1.0):
            raise ValueError(
                "Total train, validation, dan test size harus sama dengan 1."
            )

        self.train_size = train_size
        self.validation_size = validation_size
        self.test_size = test_size
        self.random_state = random_state
        self.scale_numeric = scale_numeric


    def build_pipeline(
        self, df, target, model, feature_roles=None,
        id_column=None, excluded_columns=None,
        reviewed_findings=None, readiness_certificate=None,
        allow_target_alias=False,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset tidak boleh kosong.")

        if not isinstance(target, str) or target not in df.columns:
            raise ValueError(
                f"Target '{target}' tidak ditemukan dalam dataset."
            )

        certificate = resolve_readiness_certificate(
            dataframe=df,
            target=target,
            task_type="regression",
            readiness_certificate=readiness_certificate,
            id_column=id_column,
            excluded_columns=excluded_columns,
            allow_target_alias=allow_target_alias,
        ) if readiness_certificate is not None else create_readiness_certificate(
            dataframe=df,
            target=target,
            task_type="regression",
            feature_roles=feature_roles,
            id_column=id_column,
            excluded_columns=excluded_columns,
            reviewed_findings=reviewed_findings,
        )
        X = df.loc[:, certificate["feature_columns"]].copy()

        if X.shape[1] == 0:
            raise ValueError(
                "Dataset tidak memiliki fitur selain target."
            )

        declared_feature_roles = certificate["feature_roles"]
        ordinal_features = list(declared_feature_roles["ordinal"])

        ordinal_categorical_features = [
            column
            for column in ordinal_features
            if (
                isinstance(X[column].dtype, pd.CategoricalDtype)
                and X[column].dtype.ordered
            )
        ]

        ordinal_categorical_set = set(ordinal_categorical_features)

        numeric_ordinal_features = [
            column
            for column in ordinal_features
            if column not in ordinal_categorical_set
        ]

        numeric_features = (
            list(declared_feature_roles["numerical"])
            + numeric_ordinal_features
        )

        categorical_features = list(
            declared_feature_roles["categorical"]
        )

        supported_features = set(
            numeric_features
            + categorical_features
            + ordinal_categorical_features
        )

        unsupported_features = [
            column for column in X.columns
            if column not in supported_features
        ]

        if unsupported_features:
            raise ValueError(
                "Tipe fitur belum didukung: "
                f"{unsupported_features}"
            )

        transformers = []

        if numeric_features:
            numeric_steps = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                )
            ]

            if self.scale_numeric:
                numeric_steps.append(
                    ("scaler", StandardScaler())
                )

            transformers.append(
                (
                    "numeric",
                    Pipeline(numeric_steps),
                    numeric_features
                )
            )

        if ordinal_categorical_features:
            ordinal_categories = [
                X[column].cat.categories.tolist()
                for column in ordinal_categorical_features
            ]

            ordinal_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    )
                ),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    )
                )
            ])

            transformers.append(
                (
                    "ordinal_categorical",
                    ordinal_pipeline,
                    ordinal_categorical_features
                )
            )

        if categorical_features:
            transformers.append(
                (
                    "categorical",
                    Pipeline([
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__missing__"
                            )
                        ),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=True
                            )
                        )
                    ]),
                    categorical_features
                )
            )

        if not transformers:
            raise ValueError(
                "Tidak ada fitur yang dapat diproses."
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        return Pipeline([
            ("readiness_guard", UniversalReadinessGuard(certificate)),
            (
                "sanitize_numeric",
                FunctionTransformer(
                    _replace_numeric_infinities,
                    validate=False
                )
            ),
            ("preprocessor", preprocessor),
            ("model", model)
        ])


    def prepare(
        self, df, target, feature_roles=None, id_column=None,
        excluded_columns=None, reviewed_findings=None,
        target_missing_policy="drop",
    ):

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset tidak boleh kosong.")

        if not isinstance(target, str) or target not in df.columns:
            raise ValueError(
                f"Target '{target}' tidak ditemukan dalam dataset."
            )

        if not df.index.is_unique:
            raise ValueError("Index dataset harus unik sebelum preprocessing.")

        if target_missing_policy not in {"drop", "block"}:
            raise ValueError(
                "target_missing_policy harus 'drop' atau 'block'."
            )

        y = pd.to_numeric(df[target], errors="coerce")
        valid_target = y.notna() & np.isfinite(y)
        dropped_target_rows = int((~valid_target).sum())

        if dropped_target_rows and target_missing_policy == "block":
            raise ValueError(
                f"Target memiliki {dropped_target_rows} baris kosong "
                "atau tidak valid; preprocessing diblokir."
            )

        modeling_df = df.loc[valid_target].copy()
        y = y.loc[valid_target].astype(float)

        # Gate harus memeriksa target numerik yang benar-benar akan dilatih.
        modeling_df[target] = y.to_numpy()

        if len(modeling_df) < 3:
            raise ValueError(
                "Minimal tiga baris dengan target valid diperlukan."
            )

        certificate = create_readiness_certificate(
            dataframe=modeling_df,
            target=target,
            task_type="regression",
            feature_roles=feature_roles,
            id_column=id_column,
            excluded_columns=excluded_columns,
            reviewed_findings=reviewed_findings,
        )
        certificate["target_row_policy"] = {
            "strategy": target_missing_policy,
            "dropped_rows": dropped_target_rows,
            "remaining_rows": int(len(modeling_df)),
        }

        X = modeling_df.loc[:, certificate["feature_columns"]].copy()

        if len(X) < 3:
            raise ValueError(
                "Minimal tiga baris dengan target valid diperlukan."
            )

        if X.shape[1] == 0:
            raise ValueError(
                "Dataset tidak memiliki fitur selain target."
            )

        declared_feature_roles = certificate["feature_roles"]
        ordinal_features = list(declared_feature_roles["ordinal"])

        ordinal_categorical_features = [
            column
            for column in ordinal_features
            if (
                isinstance(X[column].dtype, pd.CategoricalDtype)
                and X[column].dtype.ordered
            )
        ]

        ordinal_categorical_set = set(ordinal_categorical_features)

        numeric_ordinal_features = [
            column
            for column in ordinal_features
            if column not in ordinal_categorical_set
        ]

        numeric_features = (
            list(declared_feature_roles["numerical"])
            + numeric_ordinal_features
        )

        categorical_features = list(
            declared_feature_roles["categorical"]
        )

        supported_features = set(
            numeric_features
            + categorical_features
            + ordinal_categorical_features
        )

        unsupported_features = [
            column for column in X.columns
            if column not in supported_features
        ]

        if unsupported_features:
            raise ValueError(
                "Tipe fitur belum didukung: "
                f"{unsupported_features}"
            )

        if numeric_features:
            X[numeric_features] = X[numeric_features].replace(
                [np.inf, -np.inf],
                np.nan
            )

        transformers = []

        if numeric_features:
            numeric_steps = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                )
            ]

            if self.scale_numeric:
                numeric_steps.append(
                    ("scaler", StandardScaler())
                )

            numeric_pipeline = Pipeline(numeric_steps)

            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    numeric_features
                )
            )

        if ordinal_categorical_features:
            ordinal_categories = [
                X[column].cat.categories.tolist()
                for column in ordinal_categorical_features
            ]

            ordinal_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    )
                ),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    )
                )
            ])

            transformers.append(
                (
                    "ordinal_categorical",
                    ordinal_pipeline,
                    ordinal_categorical_features
                )
            )

        if categorical_features:
            categorical_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__missing__"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True
                    )
                )
            ])

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_features
                )
            )

        if not transformers:
            raise ValueError(
                "Tidak ada fitur yang dapat diproses."
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            train_size=self.train_size,
            random_state=self.random_state
        )

        relative_validation_size = (
            self.validation_size
            / (self.validation_size + self.test_size)
        )

        X_validation, X_test, y_validation, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=1 - relative_validation_size,
            random_state=self.random_state
        )

        X_train_processed = preprocessor.fit_transform(X_train)
        X_validation_processed = preprocessor.transform(X_validation)
        X_test_processed = preprocessor.transform(X_test)

        feature_names = preprocessor.get_feature_names_out().tolist()

        return PreprocessingResult(
            X_train=X_train_processed,
            X_validation=X_validation_processed,
            X_test=X_test_processed,
            X_train_raw=X_train.copy(),
            X_validation_raw=X_validation.copy(),
            X_test_raw=X_test.copy(),
            y_train=y_train,
            y_validation=y_validation,
            y_test=y_test,
            preprocessor=preprocessor,
            feature_names=feature_names,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            dropped_target_rows=dropped_target_rows,
            ordinal_features=ordinal_features,
            readiness_certificate=certificate,
        )
