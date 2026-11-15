import json
from pathlib import Path

import pandas as pd

from src.dataset.ml_readiness import MLReadinessEngine
from src.dataset.quality import DataQualityChecker
from src.dataset.readiness_gate import UniversalDatasetReadinessGate
from src.dataset.schema_profiler import UniversalSchemaProfiler
from src.eda.pipeline import EDAPipeline


class DatasetIntelligencePipeline:
    """
    Coordinates dataset profiling, quality analysis, ML readiness,
    EDA, and training readiness into one unified report.

    Dataset analysis remains available even when training readiness
    is BLOCKED.
    """

    def __init__(
        self,
        dataframe,
        target=None,
        task_type=None,
        feature_columns=None,
        id_column=None,
        excluded_columns=None,
        declared_roles=None,
        test_dataframe=None,
        reviewed_findings=None,
        class_imbalance_strategy=None,
        minimum_class_samples=3,
        missing_value_strategy="median_constant",
        output_dir="reports/dataset_intelligence",
        prefix="dataset",
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset tidak boleh kosong.")

        if dataframe.columns.duplicated().any():
            raise ValueError("Dataset memiliki nama kolom duplikat.")

        if target is not None:
            if not isinstance(target, str) or target not in dataframe.columns:
                raise ValueError(f"Target tidak ditemukan: {target}")

        if task_type not in {None, "classification", "regression"}:
            raise ValueError(
                "task_type harus classification, regression, atau None."
            )

        if test_dataframe is not None and not isinstance(
            test_dataframe, pd.DataFrame
        ):
            raise TypeError(
                "test_dataframe harus berupa pandas DataFrame."
            )

        self.df = dataframe.copy(deep=True)
        self.target = target
        self.task_type = task_type
        self.feature_columns = (
            list(feature_columns) if feature_columns is not None else None
        )
        self.id_column = id_column
        self.excluded_columns = list(excluded_columns or [])
        self.declared_roles = dict(declared_roles or {})
        self.test_dataframe = (
            test_dataframe.copy(deep=True)
            if test_dataframe is not None else None
        )
        self.reviewed_findings = dict(reviewed_findings or {})
        self.class_imbalance_strategy = class_imbalance_strategy
        self.minimum_class_samples = minimum_class_samples
        self.missing_value_strategy = missing_value_strategy
        self.output_dir = Path(output_dir)
        self.prefix = prefix

    def run(self, save_report=True):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Universal schema profile.
        schema_profile = UniversalSchemaProfiler(
            self.df
        ).profile(target_column=self.target)

        # 2. Broad data-quality assessment.
        quality_checker = DataQualityChecker(self.df)

        quality_analysis = quality_checker.analyze(
            target=self.target,
            test_dataframe=(
                self.test_dataframe
                if self.test_dataframe is not None
                and self.id_column is not None
                else None
            ),
            id_column=(
                self.id_column
                if self.test_dataframe is not None
                and self.id_column is not None
                else None
            ),
        )

        # 3. ML readiness and target analysis.
        ml_readiness = MLReadinessEngine(self.df).analyze(
            target=self.target,
            task_type=self.task_type,
        )

        # 4. EDA, including task-aware target analysis.
        eda = EDAPipeline(
            dataframe=self.df,
            target=self.target,
            task_type=self.task_type,
            output_dir=self.output_dir / "eda",
            prefix=self.prefix,
        ).run()

        # 5. Training readiness is evaluated independently.
        readiness_result = None
        readiness_certificate = None

        if self.target is None:
            readiness = {
                "status": "NOT_APPLICABLE",
                "ready": False,
                "reason": "Target belum ditentukan.",
                "checks": {},
                "issues": [],
            }
        else:
            readiness_result = UniversalDatasetReadinessGate().evaluate(
                dataframe=self.df,
                target_column=self.target,
                task_type=self.task_type,
                feature_columns=self.feature_columns,
                id_column=self.id_column,
                excluded_columns=self.excluded_columns,
                declared_roles=self.declared_roles,
                test_dataframe=self.test_dataframe,
                reviewed_findings=self.reviewed_findings,
                class_imbalance_strategy=self.class_imbalance_strategy,
                minimum_class_samples=self.minimum_class_samples,
                missing_value_strategy=self.missing_value_strategy,
            )

            readiness = readiness_result.to_dict()

            if readiness_result.ready:
                readiness_certificate = readiness_result.to_dict()

        # 6. Unified report.
        report = {
            "report_version": "1.0",
            "dataset": {
                "rows": int(self.df.shape[0]),
                "columns": int(self.df.shape[1]),
                "column_names": [str(c) for c in self.df.columns],
            },
            "schema_profile": schema_profile,
            "data_quality": quality_analysis,
            "ml_readiness": ml_readiness,
            "eda": eda,
            "readiness": readiness,
            "readiness_certificate": readiness_certificate,
        }

        if save_report:
            report_path = (
                self.output_dir
                / f"{self.prefix}_dataset_intelligence.json"
            )

            with report_path.open("w", encoding="utf-8") as file:
                json.dump(
                    report,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    default=str,
                )

            report["report_path"] = str(report_path)

        return report
