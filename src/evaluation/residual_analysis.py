from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, probplot, skew, spearmanr


@dataclass
class ResidualAnalysisResult:
    residuals_table: pd.DataFrame
    summary: dict
    diagnostic_plots: dict
    csv_path: str | None = None


class ResidualAnalysis:

    @staticmethod
    def analyze(
        y_true,
        y_pred,
        sample_ids=None,
        output_dir=None,
        prefix="residual"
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
                "Jumlah sample_ids harus sama dengan jumlah data."
            )

        residuals = actual - predicted
        absolute_residuals = np.abs(residuals)

        table = pd.DataFrame({
            "sample_id": sample_ids,
            "actual": actual,
            "predicted": predicted,
            "residual": residuals,
            "absolute_residual": absolute_residuals
        })

        residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else None

        residual_skewness = None
        residual_kurtosis = None

        if len(residuals) >= 3 and np.std(residuals) > 0:
            residual_skewness = float(skew(residuals))
            residual_kurtosis = float(kurtosis(residuals))

        spearman_correlation = None
        spearman_pvalue = None

        if (
            len(residuals) >= 3
            and np.std(predicted) > 0
            and np.std(absolute_residuals) > 0
        ):
            correlation = spearmanr(
                predicted,
                absolute_residuals
            )
            if np.isfinite(correlation.statistic):
                spearman_correlation = float(correlation.statistic)
                spearman_pvalue = float(correlation.pvalue)

        summary = {
            "sample_count": int(len(residuals)),
            "mean_residual": float(np.mean(residuals)),
            "median_residual": float(np.median(residuals)),
            "residual_std": residual_std,
            "mean_absolute_residual": float(np.mean(absolute_residuals)),
            "max_absolute_residual": float(np.max(absolute_residuals)),
            "max_error_sample_id": sample_ids[
                int(np.argmax(absolute_residuals))
            ],
            "skewness": residual_skewness,
            "kurtosis": residual_kurtosis,
            "spearman_abs_residual_vs_predicted": spearman_correlation,
            "spearman_pvalue": spearman_pvalue,
            "heteroscedasticity_warning": (
                spearman_pvalue is not None
                and spearman_pvalue < 0.05
                and abs(spearman_correlation) >= 0.5
            )
        }

        diagnostic_plots = {}
        csv_path = None

        if output_dir is not None:
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)

            csv_file = directory / f"{prefix}_table.csv"
            table.to_csv(csv_file, index=False)
            csv_path = str(csv_file)

            diagnostic_plots = ResidualAnalysis._create_plots(
                actual=actual,
                predicted=predicted,
                residuals=residuals,
                directory=directory,
                prefix=prefix
            )

        return ResidualAnalysisResult(
            residuals_table=table,
            summary=summary,
            diagnostic_plots=diagnostic_plots,
            csv_path=csv_path
        )

    @staticmethod
    def _create_plots(
        actual,
        predicted,
        residuals,
        directory,
        prefix
    ):
        plots = {}

        # Residuals versus predicted values
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(predicted, residuals, alpha=0.7)
        ax.axhline(0, linestyle="--", color="red")
        ax.set_title("Residuals vs Predicted")
        ax.set_xlabel("Predicted Values")
        ax.set_ylabel("Residuals")
        fig.tight_layout()

        path = directory / f"{prefix}_residuals_vs_predicted.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plots["residuals_vs_predicted"] = str(path)

        # Residual distribution
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(residuals, bins="auto", edgecolor="black")
        ax.axvline(0, linestyle="--", color="red")
        ax.set_title("Residual Distribution")
        ax.set_xlabel("Residual")
        ax.set_ylabel("Frequency")
        fig.tight_layout()

        path = directory / f"{prefix}_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plots["distribution"] = str(path)

        # Normal Q-Q plot
        fig, ax = plt.subplots(figsize=(8, 5))

        if len(residuals) >= 2:
            probplot(residuals, dist="norm", plot=ax)
            ax.set_title("Residual Normal Q-Q Plot")
        else:
            ax.text(
                0.5, 0.5,
                "At least 2 samples are required",
                ha="center",
                va="center"
            )
            ax.set_title("Residual Normal Q-Q Plot")

        fig.tight_layout()

        path = directory / f"{prefix}_qq_plot.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plots["qq_plot"] = str(path)

        return plots
