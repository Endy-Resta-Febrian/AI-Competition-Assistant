from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.regression_metrics import RegressionMetrics


@dataclass
class PredictionAnalysisResult:
    predictions_table: pd.DataFrame
    summary: dict
    csv_path: str | None = None


class PredictionAnalysis:

    @staticmethod
    def analyze(
        y_true,
        y_pred,
        sample_ids=None,
        feature_count=1,
        output_path=None
    ):
        actual = np.asarray(y_true, dtype=float).reshape(-1)
        predicted = np.asarray(y_pred, dtype=float).reshape(-1)

        if len(actual) == 0:
            raise ValueError("Data aktual tidak boleh kosong.")

        if len(actual) != len(predicted):
            raise ValueError(
                "Jumlah data aktual dan prediksi harus sama."
            )

        if not np.isfinite(actual).all():
            raise ValueError(
                "Data aktual mengandung nilai non-finite."
            )

        if not np.isfinite(predicted).all():
            raise ValueError(
                "Data prediksi mengandung nilai non-finite."
            )

        if sample_ids is None:
            sample_ids = list(range(len(actual)))
        else:
            sample_ids = list(sample_ids)

        if len(sample_ids) != len(actual):
            raise ValueError(
                "Jumlah sample_ids harus sama dengan jumlah prediksi."
            )

        error = actual - predicted
        absolute_error = np.abs(error)

        percentage_error = np.full(
            len(actual),
            np.nan,
            dtype=float
        )

        nonzero_mask = actual != 0

        percentage_error[nonzero_mask] = (
            absolute_error[nonzero_mask]
            / np.abs(actual[nonzero_mask])
        ) * 100

        predictions_table = pd.DataFrame({
            "sample_id": sample_ids,
            "actual": actual,
            "predicted": predicted,
            "error": error,
            "absolute_error": absolute_error,
            "absolute_percentage_error": percentage_error
        })

        metrics = RegressionMetrics.calculate(
            y_true=actual,
            y_pred=predicted,
            feature_count=feature_count
        )

        max_error_index = int(np.argmax(absolute_error))

        summary = {
            **metrics,
            "mean_error": float(np.mean(error)),
            "median_absolute_error": float(np.median(absolute_error)),
            "max_absolute_error": float(
                absolute_error[max_error_index]
            ),
            "max_error_sample_id": sample_ids[max_error_index],
            "overprediction_count": int(np.sum(error < 0)),
            "underprediction_count": int(np.sum(error > 0)),
            "exact_prediction_count": int(np.sum(error == 0)),
            "zero_actual_count": int(np.sum(~nonzero_mask))
        }

        csv_path = None

        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            predictions_table.to_csv(path, index=False)
            csv_path = str(path)

        return PredictionAnalysisResult(
            predictions_table=predictions_table,
            summary=summary,
            csv_path=csv_path
        )
