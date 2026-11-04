from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class EDAVisualizer:
    def __init__(self, dataframe, output_dir="reports/eda"):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        self.df = dataframe.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.numeric_columns = list(
            self.df.select_dtypes(include="number").columns
        )

        sns.set_theme(style="whitegrid")

    def plot_histograms(self, prefix="dataset"):
        saved_files = []

        for column in self.numeric_columns:
            series = self.df[column].dropna()

            if series.empty or series.nunique() <= 1:
                continue

            fig, ax = plt.subplots(figsize=(8, 5))

            sns.histplot(
                data=series,
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution of {column}")
            ax.set_xlabel(str(column))
            ax.set_ylabel("Frequency")

            fig.tight_layout()

            output = self.output_dir / f"{prefix}_{column}_histogram.png"
            fig.savefig(output, dpi=150, bbox_inches="tight")
            plt.close(fig)

            saved_files.append(str(output))

        return saved_files

    def plot_boxplots(self, prefix="dataset"):
        saved_files = []

        for column in self.numeric_columns:
            series = self.df[column].dropna()

            if series.empty or series.nunique() <= 1:
                continue

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.boxplot(x=series, ax=ax)

            ax.set_title(f"Boxplot of {column}")
            ax.set_xlabel(str(column))

            fig.tight_layout()

            output = self.output_dir / f"{prefix}_{column}_boxplot.png"
            fig.savefig(output, dpi=150, bbox_inches="tight")
            plt.close(fig)

            saved_files.append(str(output))

        return saved_files

    def plot_correlation_heatmap(self, prefix="dataset"):
        if len(self.numeric_columns) < 2:
            return None

        correlation = self.df[self.numeric_columns].corr()

        fig, ax = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            ax=ax
        )

        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()

        output = self.output_dir / f"{prefix}_correlation_heatmap.png"
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return str(output)

    def plot_target_distribution(self, target, prefix="dataset"):
        if target not in self.df.columns:
            raise ValueError(f"Target '{target}' tidak ditemukan.")

        series = self.df[target].dropna()

        if series.empty:
            raise ValueError("Kolom target seluruhnya kosong.")

        counts = series.value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.barplot(
            x=counts.index.astype(str),
            y=counts.values,
            ax=ax
        )

        ax.set_title(f"Target Distribution: {target}")
        ax.set_xlabel(str(target))
        ax.set_ylabel("Frequency")

        fig.tight_layout()

        output = self.output_dir / f"{prefix}_{target}_distribution.png"
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return str(output)

    def generate_all(self, target=None, prefix="dataset"):
        results = {
            "histograms": self.plot_histograms(prefix),
            "boxplots": self.plot_boxplots(prefix),
            "correlation_heatmap": self.plot_correlation_heatmap(prefix),
            "target_distribution": None
        }

        if target is not None:
            results["target_distribution"] = (
                self.plot_target_distribution(target, prefix)
            )

        results["total_files"] = (
            len(results["histograms"])
            + len(results["boxplots"])
            + int(results["correlation_heatmap"] is not None)
            + int(results["target_distribution"] is not None)
        )

        return results
