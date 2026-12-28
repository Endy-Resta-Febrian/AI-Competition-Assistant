import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.eda.relationships import is_discrete, is_mostly_unique


MAX_ANNOTATED_COLUMNS = 15
MAX_BARS = 30
MAX_CATEGORIES = 20
MAX_CLASS_CHARTS = 12
MAX_CLASSES = 10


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

    @staticmethod
    def _safe_filename(value):
        safe_name = re.sub(r'[<>:"/\\|?*]', "_", str(value))
        safe_name = safe_name.strip(" .")
        return safe_name or "column"

    def plot_histograms(self, prefix="dataset"):
        saved_files = []

        for column in self.numeric_columns:
            series = self.df[column].dropna()

            if series.empty or series.nunique() <= 1:
                continue

            fig, ax = plt.subplots(figsize=(8, 5))

            sns.histplot(data=series, kde=True, ax=ax)

            ax.set_title(f"Distribution of {column}")
            ax.set_xlabel(str(column))
            ax.set_ylabel("Frequency")

            fig.tight_layout()

            output = (
                self.output_dir
                / f"{prefix}_{self._safe_filename(column)}_histogram.png"
            )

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

            output = (
                self.output_dir
                / f"{prefix}_{self._safe_filename(column)}_boxplot.png"
            )

            fig.savefig(output, dpi=150, bbox_inches="tight")
            plt.close(fig)

            saved_files.append(str(output))

        return saved_files

    def plot_correlation_heatmap(self, prefix="dataset"):
        if len(self.numeric_columns) < 2:
            return None

        # A constant column has no correlation: only an empty row and column.
        varying = [
            column for column in self.numeric_columns
            if self.df[column].nunique() > 1
        ]
        if len(varying) < 2:
            return None

        correlation = self.df[varying].corr()

        # Numbers in the cells are only readable while the cells are large.
        size = min(max(12, 0.32 * len(varying)), 30)
        fig, ax = plt.subplots(figsize=(size, size * 10 / 12))

        sns.heatmap(
            correlation,
            annot=len(varying) <= MAX_ANNOTATED_COLUMNS,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            xticklabels=True,
            yticklabels=True,
            ax=ax
        )

        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()

        output = self.output_dir / f"{prefix}_correlation_heatmap.png"

        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return str(output)

    def plot_target_distribution(
        self, target, prefix="dataset", target_task_type=None
    ):
        if target not in self.df.columns:
            raise ValueError(f"Target '{target}' tidak ditemukan.")

        series = self.df[target].dropna()

        if series.empty:
            raise ValueError("Kolom target seluruhnya kosong.")

        numeric = (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        )
        counts = series.value_counts()
        title = f"Target Distribution: {target}"

        fig, ax = plt.subplots(figsize=(8, 5))

        if (
            numeric
            and target_task_type != "classification"
            and len(counts) > MAX_BARS
        ):
            sns.histplot(data=series, kde=True, ax=ax)
        else:
            if len(counts) > MAX_BARS:
                title += f" ({MAX_BARS} of {len(counts)} classes, most frequent)"
                counts = counts.head(MAX_BARS)
            items = sorted(
                counts.items(),
                key=lambda item: item[0] if numeric else str(item[0]),
            )
            labels = [str(value) for value, _ in items]
            sns.barplot(x=labels, y=[int(count) for _, count in items], ax=ax)
            if len(labels) > 10 or max(map(len, labels)) > 12:
                ax.tick_params(axis="x", labelrotation=90)

        ax.set_title(title)
        ax.set_xlabel(str(target))
        ax.set_ylabel("Frequency")

        fig.tight_layout()

        output = (
            self.output_dir
            / f"{prefix}_{self._safe_filename(target)}_distribution.png"
        )

        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return str(output)

    def plot_target_relationships(self, target, prefix="dataset"):
        if target not in self.df.columns:
            raise ValueError(f"Target '{target}' tidak ditemukan.")

        if not pd.api.types.is_numeric_dtype(self.df[target]):
            return []

        saved_files = []
        target_series = pd.to_numeric(
            self.df[target],
            errors="coerce"
        )

        for feature in self.numeric_columns:
            if feature == target:
                continue

            paired = pd.DataFrame({
                "feature": self.df[feature],
                "target": target_series
            }).dropna()

            if len(paired) < 2:
                continue

            if (
                paired["feature"].nunique() <= 1
                or paired["target"].nunique() <= 1
            ):
                continue

            fig, ax = plt.subplots(figsize=(8, 5))

            sns.regplot(
                data=paired,
                x="feature",
                y="target",
                ci=None,
                scatter_kws={"alpha": 0.7},
                line_kws={"color": "red"},
                ax=ax
            )

            ax.set_title(f"{target} vs {feature}")
            ax.set_xlabel(str(feature))
            ax.set_ylabel(str(target))

            fig.tight_layout()

            output = (
                self.output_dir
                / (
                    f"{prefix}_{self._safe_filename(target)}"
                    f"_vs_{self._safe_filename(feature)}.png"
                )
            )

            fig.savefig(output, dpi=150, bbox_inches="tight")
            plt.close(fig)

            saved_files.append(str(output))

        return saved_files

    def _save(self, fig, name):
        fig.tight_layout()
        output = self.output_dir / name
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(output)

    def plot_categories(self, prefix="dataset", target=None):
        """Row counts of each category column; IDs and free text are skipped."""
        saved_files = []

        for column in self.df.columns:
            series = self.df[column].dropna()

            if (
                column == target
                or column in self.numeric_columns
                or series.nunique() <= 1
                or is_mostly_unique(series)
            ):
                continue

            counts = series.astype(str).value_counts()
            title = f"Categories of {column}"
            if len(counts) > MAX_CATEGORIES:
                title += f" ({MAX_CATEGORIES} of {len(counts)}, most frequent)"
                counts = counts.head(MAX_CATEGORIES)

            fig, ax = plt.subplots(figsize=(8, 1.5 + 0.3 * len(counts)))
            sns.barplot(x=counts.to_numpy(), y=counts.index.tolist(), ax=ax)
            ax.set_title(title)
            ax.set_xlabel("Rows")
            ax.set_ylabel(str(column))
            saved_files.append(self._save(
                fig, f"{prefix}_{self._safe_filename(column)}_categories.png"
            ))

        return saved_files

    def plot_class_relationships(
        self, target, relationships, prefix="dataset"
    ):
        """One chart for each of the features that separate the classes best."""
        by_name = {str(column): column for column in self.df.columns}
        strongest = [
            (by_name[name], item["strength"])
            for name, item in relationships.items() if item["strength"]
        ][:MAX_CLASS_CHARTS]
        classes = self.df[target].value_counts().head(MAX_CLASSES).index
        order = sorted(
            classes,
            key=str if self.df[target].dtype.kind not in "iuf" else None,
        )
        saved_files = []

        for column, strength in strongest:
            paired = self.df.loc[
                self.df[target].isin(order), [column, target]
            ].dropna()
            if paired.empty:
                continue

            fig, ax = plt.subplots(figsize=(8, 5))
            if is_discrete(paired[column]):
                top = paired[column].value_counts().head(MAX_CATEGORIES).index
                shares = pd.crosstab(
                    paired[column], paired[target], normalize="index"
                ).loc[lambda table: table.index.isin(top)]
                # Not shares[[...]]: a list of True/False selects rows.
                shares.reindex(
                    columns=[c for c in order if c in shares.columns]
                ).plot.bar(
                    stacked=True, ax=ax, width=0.8
                )
                ax.set_ylabel("Share of rows")
                ax.legend(
                    title=str(target), bbox_to_anchor=(1.01, 1),
                    loc="upper left",
                )
            else:
                present = [c for c in order if (paired[target] == c).any()]
                names = [str(c) for c in present]
                groups = [
                    paired.loc[paired[target] == c, column] for c in present
                ]
                if all(g.quantile(0.25) == g.quantile(0.75) for g in groups):
                    # Mostly one value, often zero: every box would be flat.
                    ax.bar(names, [group.mean() for group in groups])
                    ax.set_ylabel(f"Mean of {column}")
                else:
                    ax.boxplot(groups, tick_labels=names, showfliers=False)
                    ax.set_ylabel(str(column))
            ax.set_xlabel(
                str(column) if is_discrete(paired[column]) else str(target)
            )
            ax.set_title(f"{column} and {target} (strength {strength:.2f})")
            saved_files.append(self._save(
                fig,
                f"{prefix}_{self._safe_filename(target)}"
                f"_by_{self._safe_filename(column)}.png",
            ))

        return saved_files

    def generate_all(
        self,
        target=None,
        prefix="dataset",
        target_task_type=None,
        class_relationships=None,
    ):
        results = {
            "histograms": self.plot_histograms(prefix),
            "boxplots": self.plot_boxplots(prefix),
            "correlation_heatmap": self.plot_correlation_heatmap(prefix),
            "target_distribution": None,
            "target_relationships": [],
            "categories": self.plot_categories(prefix, target),
            "class_relationships": []
        }

        if target is not None:
            results["target_distribution"] = (
                self.plot_target_distribution(
                    target, prefix, target_task_type
                )
            )

            if target_task_type in {None, "regression"}:
                results["target_relationships"] = (
                    self.plot_target_relationships(target, prefix)
                )

            if class_relationships:
                results["class_relationships"] = (
                    self.plot_class_relationships(
                        target, class_relationships, prefix
                    )
                )

        results["total_files"] = (
            len(results["histograms"])
            + len(results["boxplots"])
            + int(results["correlation_heatmap"] is not None)
            + int(results["target_distribution"] is not None)
            + len(results["target_relationships"])
            + len(results["categories"])
            + len(results["class_relationships"])
        )

        return results
