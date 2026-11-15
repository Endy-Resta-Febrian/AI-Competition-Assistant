import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class UniversalReadinessGuard(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible guard that requires a READY certificate
    before any downstream pipeline step can fit.
    """

    def __init__(self, readiness_certificate):
        self.readiness_certificate = readiness_certificate

    def fit(self, X, y=None):
        certificate = self.readiness_certificate

        if hasattr(certificate, "to_dict"):
            certificate = certificate.to_dict()

        if not isinstance(certificate, dict):
            raise TypeError(
                "Readiness certificate harus berupa dictionary "
                "atau readiness result yang mendukung to_dict()."
            )

        if (
            certificate.get("status") != "READY"
            or certificate.get("ready") is not True
        ):
            raise ValueError(
                "Training diblokir: dataset tidak memiliki "
                "readiness certificate berstatus READY."
            )

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Readiness Guard membutuhkan pandas DataFrame "
                "agar identitas fitur dapat diverifikasi."
            )

        expected_columns = certificate.get("feature_columns")

        if not isinstance(expected_columns, list) or not expected_columns:
            raise ValueError(
                "Readiness certificate tidak memiliki feature_columns."
            )

        actual_columns = list(X.columns)

        if actual_columns != expected_columns:
            raise ValueError(
                "Kolom atau urutan fitur berbeda dari dataset "
                "yang telah dinyatakan READY. "
                f"Expected={expected_columns}, actual={actual_columns}"
            )

        if y is None:
            raise ValueError(
                "Target training wajib diberikan kepada Readiness Guard."
            )

        target = np.asarray(y)

        if target.ndim != 1:
            raise ValueError("Target training harus satu dimensi.")

        if len(target) != len(X):
            raise ValueError(
                "Jumlah baris fitur dan target tidak sama."
            )

        if pd.isna(target).any():
            raise ValueError(
                "Target training mengandung missing value."
            )

        if len(pd.unique(target)) < 2:
            raise ValueError(
                "Target training harus memiliki minimal dua nilai unik."
            )

        task_type = certificate.get("task_type")

        if task_type == "regression":
            numeric_target = pd.to_numeric(
                pd.Series(target),
                errors="coerce",
            )

            if numeric_target.isna().any():
                raise ValueError(
                    "Target regression harus numerik dan finite."
                )

            if not np.isfinite(numeric_target.to_numpy()).all():
                raise ValueError(
                    "Target regression mengandung nilai non-finite."
                )

        elif task_type == "classification":
            expected_variant = certificate.get("task_variant")
            actual_variant = (
                "binary" if len(pd.unique(target)) == 2
                else "multiclass"
            )

            if expected_variant != actual_variant:
                raise ValueError(
                    "Task variant target berbeda dari readiness "
                    f"certificate: expected={expected_variant}, "
                    f"actual={actual_variant}."
                )
        else:
            raise ValueError(
                f"Task type dalam certificate tidak valid: {task_type}"
            )

        self.feature_names_in_ = np.asarray(
            actual_columns,
            dtype=object,
        )
        self.n_features_in_ = len(actual_columns)
        self.is_fitted_ = True

        return self

    def transform(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError(
                "Readiness Guard belum menjalankan fit()."
            )

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Readiness Guard membutuhkan pandas DataFrame."
            )

        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError(
                "Struktur fitur berubah setelah readiness validation."
            )

        return X
