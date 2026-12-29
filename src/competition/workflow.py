from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.competition.loader import load_competition_spec
from src.competition.dataset_mapper import DatasetMapper
from src.cleaning.classification_preprocessing import (
    ClassificationPreprocessor,
)
from src.training.classification_trainer import ClassificationTrainer
from src.evaluation.classification_model_comparison import (
    ClassificationModelComparison,
)
from src.evaluation.classification_model_selection import (
    ClassificationModelSelector,
)
from src.evaluation.classification_final_evaluation import (
    ClassificationFinalEvaluator,
)


@dataclass
class AuditPriorityResult:
    spec: object
    mapping: dict
    preprocessing_result: object
    training_result: object
    comparison_result: object
    selection_result: object
    final_evaluation_result: object


class AuditPriorityWorkflow:

    def __init__(self, spec_path):
        self.spec_path = Path(spec_path)

    def run(self):
        # 1. Load competition specification.
        spec = load_competition_spec(self.spec_path)

        if spec.task_type != "classification":
            raise ValueError(
                "The audit priority workflow only supports classification."
            )

        if spec.audit_fraction != 0.05:
            raise ValueError(
                "The audit priority workflow requires an audit fraction of exactly 0.05."
            )

        # 2. Validate dataset and feature mapping.
        mapping = DatasetMapper(spec).map()

        if not mapping["valid"]:
            raise ValueError(
                "Dataset mapping failed: "
                + "; ".join(mapping.get("errors", []))
            )

        checks = mapping.get("checks", {})

        if checks.get("target_absent_from_test") is not True:
            raise ValueError(
                "Target leakage detected: target column must be "
                "absent from test.csv."
            )

        if mapping.get("submission", {}).get(
            "id_order_matches"
        ) is not True:
            raise ValueError(
                "Sample submission IDs do not match test.csv order."
            )

        # 3. Load only approved training features and target.
        train_path = Path(spec.dataset.train_path)

        if not train_path.is_file():
            raise FileNotFoundError(
                f"Training dataset not found: {train_path}"
            )

        dataframe = pd.read_csv(
            train_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        feature_columns = mapping["feature_columns"]
        target = spec.target_column

        missing_columns = [
            column
            for column in feature_columns + [target]
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Required training columns are missing: "
                f"{missing_columns}"
            )

        target_values = set(dataframe[target].dropna().unique())

        if dataframe[target].isna().any():
            raise ValueError(
                "Training target contains missing values."
            )

        if target_values != {0, 1}:
            raise ValueError(
                "The binary target must contain exactly labels 0 and 1. "
                f"Observed: {sorted(target_values, key=str)}"
            )

        # ID and target are deliberately excluded from model features.
        model_dataframe = dataframe[
            feature_columns + [target]
        ].copy()

        # Preserve the unresolved label-semantics warning in the spec.
        unresolved_issues = [
            issue
            for issue in spec.issues
            if issue.resolution_required
        ]

        metadata = getattr(spec, "metadata", None) or {}

        # 4. Preprocessing.
        preprocessing_result = ClassificationPreprocessor().prepare(
            model_dataframe,
            target,
            feature_roles=mapping["feature_roles"],
            reviewed_findings=metadata.get("reviewed_findings"),
            class_imbalance_strategy=metadata.get(
                "class_imbalance_strategy"
            ),
        )

        # 5. Model training.
        training_result = ClassificationTrainer(
            positive_label=1
        ).train(preprocessing_result)

        if not training_result.models:
            raise RuntimeError(
                "No classification model was trained successfully. "
                f"Errors: {training_result.errors}"
            )

        # 6. Model comparison using validation data.
        comparison_result = ClassificationModelComparison(
            audit_fraction=spec.audit_fraction
        ).compare(
            training_result,
            preprocessing_result,
        )

        if comparison_result.comparison_table.empty:
            raise RuntimeError(
                "No model produced valid validation metrics. "
                f"Errors: {comparison_result.errors}"
            )

        # 7. Model selection.
        selection_result = ClassificationModelSelector(
            expected_audit_fraction=spec.audit_fraction
        ).select(comparison_result)

        # 8. Final evaluation on the held-out portion of train.csv.
        final_evaluation_result = ClassificationFinalEvaluator(
            audit_fraction=spec.audit_fraction,
            preprocessor=ClassificationPreprocessor(),
        ).evaluate(
            selection_result,
            training_result,
            preprocessing_result,
        )

        return AuditPriorityResult(
            spec=spec,
            mapping=mapping,
            preprocessing_result=preprocessing_result,
            training_result=training_result,
            comparison_result=comparison_result,
            selection_result=selection_result,
            final_evaluation_result=final_evaluation_result,
        )
