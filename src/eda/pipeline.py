import json
from pathlib import Path

import pandas as pd

from src.eda.descriptive import DescriptiveStatistics
from src.eda.distribution import DistributionAnalyzer
from src.eda.visualization import EDAVisualizer


class EDAPipeline:
    def __init__(
        self,
        dataframe,
        target=None,
        output_dir="reports/eda",
        prefix="dataset"
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        self.df = dataframe.copy()
        self.target = target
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

        results = {
            "dataset": {
                "rows": int(self.df.shape[0]),
                "columns": int(self.df.shape[1]),
                "column_names": self.df.columns.tolist()
            },
            "descriptive_statistics": descriptive.analyze(),
            "distribution_analysis": distribution.analyze(
                target=self.target
            ),
            "visualizations": visualizer.generate_all(
                target=self.target,
                prefix=self.prefix
            )
        }

        report_path = (
            self.output_dir / f"{self.prefix}_eda_report.json"
        )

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
