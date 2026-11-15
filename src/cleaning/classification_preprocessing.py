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
class ClassificationPreprocessingResult:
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
    classes: list
    ordinal_features: list
    readiness_certificate: dict


class ClassificationPreprocessor:

    def __init__(
        self,
        train_size=0.70,
        validation_size=0.15,
        test_size=0.15,
        random_state=42,
        scale_numeric=True
    ):
        sizes = [train_size, validation_size, test_size]

        if any(
            isinstance(size, bool)
            or not isinstance(size, (int, float))
            or size <= 0
            or size >= 1
            for size in sizes
        ):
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

    @staticmethod
    def _get_ordered_categorical_features(X, feature_roles):
        if feature_roles is None:
            return []

        return [
            column
            for column in feature_roles.get("ordinal", [])
            if column in X.columns
            and isinstance(X[column].dtype, pd.CategoricalDtype)
            and X[column].dtype.ordered
        ]

    def _validate_features(self, X, feature_roles=None):
        if X.shape[1] == 0:
            raise ValueError(
                "Dataset tidak memiliki fitur selain target."
            )

        if X.columns.duplicated().any():
            raise ValueError(
                "Nama kolom fitur tidak boleh duplikat."
            )

        if feature_roles is None:
            numeric_features = X.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_features = X.select_dtypes(
                include=["object", "category", "bool", "string"]
            ).columns.tolist()
        else:
            if not isinstance(feature_roles, dict):
                raise TypeError(
                    "feature_roles harus berupa dictionary."
                )

            allowed_roles = {"categorical", "ordinal", "numerical"}
            unknown_roles = set(feature_roles) - allowed_roles

            if unknown_roles:
                raise ValueError(
                    f"Jenis feature role tidak dikenal: "
                    f"{sorted(unknown_roles)}"
                )

            role_columns = {}
            for role in allowed_roles:
                columns = feature_roles.get(role, [])

                if (
                    not isinstance(columns, list)
                    or any(
                        not isinstance(column, str) or not column.strip()
                        for column in columns
                    )
                    or len(columns) != len(set(columns))
                ):
                    raise ValueError(
                        f"feature_roles.{role} harus berupa daftar "
                        "nama kolom unik dan tidak kosong."
                    )

                role_columns[role] = set(columns)

            overlap = (
                (role_columns["categorical"] & role_columns["ordinal"])
                | (role_columns["categorical"] & role_columns["numerical"])
                | (role_columns["ordinal"] & role_columns["numerical"])
            )

            if overlap:
                raise ValueError(
                    "Feature roles saling tumpang tindih: "
                    f"{sorted(overlap)}"
                )

            declared_columns = set().union(*role_columns.values())
            actual_columns = set(X.columns)

            unknown_columns = declared_columns - actual_columns
            missing_columns = actual_columns - declared_columns

            if unknown_columns:
                raise ValueError(
                    "Feature roles berisi kolom yang tidak ditemukan: "
                    f"{sorted(unknown_columns)}"
                )

            if missing_columns:
                raise ValueError(
                    "Feature roles belum mencakup semua fitur: "
                    f"{sorted(missing_columns)}"
                )

            non_numeric_numerical = [
                column for column in X.columns
                if column in role_columns["numerical"]
                and not pd.api.types.is_numeric_dtype(X[column].dtype)
            ]

            if non_numeric_numerical:
                raise ValueError(
                    "Fitur numerical harus bertipe numerik: "
                    f"{non_numeric_numerical}"
                )

            invalid_ordinal = [
                column for column in X.columns
                if column in role_columns["ordinal"]
                and not (
                    pd.api.types.is_numeric_dtype(X[column].dtype)
                    or (
                        isinstance(X[column].dtype, pd.CategoricalDtype)
                        and X[column].dtype.ordered
                    )
                )
            ]

            if invalid_ordinal:
                raise ValueError(
                    "Fitur ordinal harus bertipe numerik atau "
                    "ordered categorical: "
                    f"{invalid_ordinal}"
                )

            numeric_features = [
                column for column in X.columns
                if (
                    column in role_columns["numerical"]
                    or (
                        column in role_columns["ordinal"]
                        and pd.api.types.is_numeric_dtype(X[column].dtype)
                    )
                )
            ]

            categorical_features = [
                column for column in X.columns
                if column in role_columns["categorical"]
            ]

        ordinal_categorical_features = (
            self._get_ordered_categorical_features(X, feature_roles)
        )

        supported_features = set(
            numeric_features
            + categorical_features
            + ordinal_categorical_features
        )

        unsupported_features = [
            column for column in X.columns
            if column not in supported_features
            or not (
                pd.api.types.is_numeric_dtype(X[column].dtype)
                or pd.api.types.is_object_dtype(X[column].dtype)
                or isinstance(
                    X[column].dtype,
                    (
                        pd.CategoricalDtype,
                        pd.StringDtype,
                    )
                )
                or pd.api.types.is_bool_dtype(X[column].dtype)
            )
        ]

        if unsupported_features:
            raise ValueError(
                "Tipe fitur belum didukung: "
                f"{unsupported_features}"
            )

        if not numeric_features and not categorical_features and not ordinal_categorical_features:
            raise ValueError(
                "Tidak ada fitur yang dapat diproses."
            )

        return numeric_features, categorical_features

    def _build_preprocessor(
        self,
        numeric_features,
        categorical_features,
        ordinal_categorical_features=None,
        ordinal_categories=None,
    ):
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
            if ordinal_categories is None:
                raise ValueError(
                    "Urutan kategori ordinal harus disediakan."
                )

            transformers.append(
                (
                    "ordinal_categorical",
                    Pipeline([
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
                    ]),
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

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

    def build_pipeline(
        self, df, target, model, feature_roles=None,
        id_column=None, excluded_columns=None,
        reviewed_findings=None, class_imbalance_strategy=None,
        readiness_certificate=None,
        allow_target_alias=False,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset tidak boleh kosong.")

        if df.columns.duplicated().any():
            raise ValueError(
                "Nama kolom dataset tidak boleh duplikat."
            )

        if not isinstance(target, str) or target not in df.columns:
            raise ValueError(
                f"Target '{target}' tidak ditemukan dalam dataset."
            )

        certificate = resolve_readiness_certificate(
            dataframe=df,
            target=target,
            task_type="classification",
            readiness_certificate=readiness_certificate,
            id_column=id_column,
            excluded_columns=excluded_columns,
            allow_target_alias=allow_target_alias,
        ) if readiness_certificate is not None else create_readiness_certificate(
            dataframe=df,
            target=target,
            task_type="classification",
            feature_roles=feature_roles,
            id_column=id_column,
            excluded_columns=excluded_columns,
            reviewed_findings=reviewed_findings,
            class_imbalance_strategy=class_imbalance_strategy,
        )
        X = df.loc[:, certificate["feature_columns"]].copy()

        certified_roles = certificate["feature_roles"]
        numeric_features, categorical_features = (
            self._validate_features(X, certified_roles)
        )
        ordinal_categorical_features = (
            self._get_ordered_categorical_features(X, certified_roles)
        )
        ordinal_features = list(certified_roles["ordinal"])

        ordinal_categories = [
            X[column].cat.categories.tolist()
            for column in ordinal_categorical_features
        ]

        preprocessor = self._build_preprocessor(
            numeric_features,
            categorical_features,
            ordinal_categorical_features,
            ordinal_categories,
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
        class_imbalance_strategy=None, target_missing_policy="drop",
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset tidak boleh kosong.")

        if df.columns.duplicated().any():
            raise ValueError(
                "Nama kolom dataset tidak boleh duplikat."
            )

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

        y = df[target].copy()
        valid_target = y.notna()

        if pd.api.types.is_numeric_dtype(y.dtype):
            numeric_y = pd.to_numeric(y, errors="coerce")
            valid_target &= np.isfinite(numeric_y)

        dropped_target_rows = int((~valid_target).sum())

        if dropped_target_rows and target_missing_policy == "block":
            raise ValueError(
                f"Target memiliki {dropped_target_rows} baris kosong "
                "atau tidak valid; preprocessing diblokir."
            )

        modeling_df = df.loc[valid_target].copy()
        y = modeling_df[target].copy()

        if len(modeling_df) < 3:
            raise ValueError(
                "Minimal tiga baris dengan target valid diperlukan."
            )

        certificate = create_readiness_certificate(
            dataframe=modeling_df,
            target=target,
            task_type="classification",
            feature_roles=feature_roles,
            id_column=id_column,
            excluded_columns=excluded_columns,
            reviewed_findings=reviewed_findings,
            class_imbalance_strategy=class_imbalance_strategy,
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

        if y.nunique() < 2:
            raise ValueError(
                "Klasifikasi membutuhkan minimal dua kelas target."
            )

        class_counts = y.value_counts()

        if (class_counts < 3).any():
            raise ValueError(
                "Setiap kelas membutuhkan minimal tiga sampel "
                "agar dapat dibagi ke tiga partisi."
            )

        classes = y.drop_duplicates().tolist()

        certified_roles = certificate["feature_roles"]
        numeric_features, categorical_features = (
            self._validate_features(X, certified_roles)
        )
        ordinal_categorical_features = (
            self._get_ordered_categorical_features(X, certified_roles)
        )
        ordinal_features = list(certified_roles["ordinal"])

        try:
            X_train, X_temp, y_train, y_temp = train_test_split(
                X,
                y,
                train_size=self.train_size,
                random_state=self.random_state,
                stratify=y
            )

            relative_validation_size = (
                self.validation_size
                / (self.validation_size + self.test_size)
            )

            X_validation, X_test, y_validation, y_test = (
                train_test_split(
                    X_temp,
                    y_temp,
                    test_size=1 - relative_validation_size,
                    random_state=self.random_state,
                    stratify=y_temp
                )
            )
        except ValueError as exc:
            raise ValueError(
                "Stratified split gagal. Jumlah sampel per kelas "
                "belum mencukupi untuk rasio pembagian yang diminta."
            ) from exc

        ordinal_categories = [
            X[column].cat.categories.tolist()
            for column in ordinal_categorical_features
        ]

        preprocessor = self._build_preprocessor(
            numeric_features,
            categorical_features,
            ordinal_categorical_features,
            ordinal_categories,
        )

        X_train_clean = _replace_numeric_infinities(X_train)

        X_train_processed = preprocessor.fit_transform(
            X_train_clean
        )

        X_validation_processed = preprocessor.transform(
            _replace_numeric_infinities(X_validation)
        )

        X_test_processed = preprocessor.transform(
            _replace_numeric_infinities(X_test)
        )

        feature_names = preprocessor.get_feature_names_out().tolist()

        return ClassificationPreprocessingResult(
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
            classes=classes,
            ordinal_features=ordinal_features,
            readiness_certificate=certificate,
        )
