import numpy as np
from numbers import Integral

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class RegressionMetrics:

    @staticmethod
    def calculate(y_true, y_pred, feature_count=1):

        if (
            isinstance(feature_count, bool)
            or not isinstance(feature_count, Integral)
            or feature_count < 0
        ):
            raise ValueError(
                "Jumlah fitur harus berupa integer nonnegatif."
            )

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.ndim != 1:
            raise ValueError(
                "Data aktual harus berupa vektor 1 dimensi."
            )

        if y_pred.ndim != 1:
            raise ValueError(
                "Data prediksi harus berupa vektor 1 dimensi."
            )

        if len(y_true) == 0:
            raise ValueError(
                "Data aktual tidak boleh kosong."
            )

        if len(y_true) != len(y_pred):
            raise ValueError(
                "Jumlah data aktual dan prediksi harus sama."
            )

        if not np.isfinite(y_true).all():
            raise ValueError(
                "Data aktual mengandung nilai non-finite."
            )

        if not np.isfinite(y_pred).all():
            raise ValueError(
                "Data prediksi mengandung nilai non-finite."
            )

        sample_count = len(y_true)

        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_true, y_pred)

        adjusted_r2 = None

        if sample_count > feature_count + 1:
            adjusted_r2 = float(
                1 - (
                    (1 - r2)
                    * (sample_count - 1)
                    / (sample_count - feature_count - 1)
                )
            )

        nonzero_mask = y_true != 0

        mape = None

        if nonzero_mask.any():
            mape = float(
                np.mean(
                    np.abs(
                        (
                            y_true[nonzero_mask]
                            - y_pred[nonzero_mask]
                        )
                        / y_true[nonzero_mask]
                    )
                ) * 100
            )

        return {
            "mae": float(mae),
            "mse": float(mse),
            "rmse": rmse,
            "r2": float(r2),
            "adjusted_r2": adjusted_r2,
            "mape": mape,
            "sample_count": sample_count,
            "feature_count": feature_count
        }
