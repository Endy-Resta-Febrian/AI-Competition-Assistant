import json
from pathlib import Path

import pandas as pd

from src.dataset.ml_readiness import MLReadinessEngine
from src.eda.descriptive import DescriptiveStatistics
from src.eda.distribution import DistributionAnalyzer
from src.eda.regression_target import RegressionTargetAnalyzer
from src.eda.relationships import (
    analyze_class_relationships,
    analyze_duplicates,
)
from src.eda.visualization import EDAVisualizer
from src.features.insights import summarize_features


class EDAPipeline:
    def __init__(
        self,
        dataframe,
        target=None,
        output_dir="reports/eda",
        prefix="dataset",
        task_type=None,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        if task_type not in {None, "classification", "regression"}:
            raise ValueError(
                "task_type harus classification, regression, atau None."
            )

        if target is not None:
            if not isinstance(target, str) or target not in dataframe.columns:
                raise ValueError(
                    f"Target '{target}' tidak ditemukan dalam dataset."
                )

        self.df = dataframe.copy()
        self.target = target
        self.task_type = task_type
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self):
        descriptive = DescriptiveStatistics(self.df)
        distribution = DistributionAnalyzer(self.df)
        visualizer = EDAVisualizer(
            self.df,
            output_dir=self.output_dir
        )

        target_task_detection = None
        target_analysis = None
        regression_target_analysis = None
        classification_target_analysis = None
        class_relationships = None

        if self.target is not None:
            engine = MLReadinessEngine(self.df)
            target_task_detection = engine.determine_task_type(
                self.target,
                task_type=self.task_type,
            )

            detected_task = target_task_detection["task_type"]

            if detected_task == "regression":
                regression_target_analysis = RegressionTargetAnalyzer(
                    self.df,
                    target=self.target
                ).analyze()
                target_details = regression_target_analysis

            elif detected_task == "classification":
                classification_target_analysis = engine.analyze_target(
                    self.target,
                    target_task_detection,
                )
                target_details = classification_target_analysis
                class_relationships = analyze_class_relationships(
                    self.df, self.target
                )

            else:
                target_details = None

            target_analysis = {
                "target": self.target,
                "task_type": detected_task,
                "task_status": target_task_detection["status"],
                "available": (
                    target_details is not None
                    and target_details.get("available", True)
                ),
                "details": target_details,
                "warning": (
                    None if target_details is not None else (
                        "Jenis task belum dapat ditentukan. "
                        "Berikan task_type='classification' atau "
                        "task_type='regression' secara eksplisit."
                    )
                ),
            }

        distribution_analysis = distribution.analyze(target=self.target)

        visualization_task = (
            target_task_detection["task_type"]
            if target_task_detection is not None
            else None
        )
        if self.target is not None and visualization_task is None:
            visualization_task = "ambiguous"

        results = {
            "dataset": {
                "rows": int(self.df.shape[0]),
                "columns": int(self.df.shape[1]),
                "column_names": self.df.columns.tolist()
            },
            "duplicates": analyze_duplicates(self.df),
            "descriptive_statistics": descriptive.analyze(),
            "distribution_analysis": distribution_analysis,
            "target_task_detection": target_task_detection,
            "target_analysis": target_analysis,
            "regression_target_analysis": regression_target_analysis,
            "classification_target_analysis": classification_target_analysis,
            "class_relationships": class_relationships,
            "feature_insights": summarize_features(
                self.df,
                target=self.target,
                task_type=(
                    target_task_detection["task_type"]
                    if target_task_detection is not None else None
                ),
            ),
            "visualizations": visualizer.generate_all(
                target=self.target,
                prefix=self.prefix,
                target_task_type=visualization_task,
                class_relationships=class_relationships,
            )
        }

        report_path = self.output_dir / f"{self.prefix}_eda_report.json"
        with report_path.open("w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        results["report_path"] = str(report_path)
        return results
