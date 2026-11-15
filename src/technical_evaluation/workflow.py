from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.competition.dataset_mapper import DatasetMapper
from src.competition.loader import load_competition_spec
from src.technical_evaluation.engine import TechnicalEvaluationEngine
from src.technical_evaluation.report_writer import ReportWriter
from src.technical_evaluation.result import TechnicalEvaluationResult


@dataclass
class TechnicalEvaluationWorkflowResult:
    spec: object
    mapping: dict
    evaluation_result: TechnicalEvaluationResult
    report_path: Path


class TechnicalEvaluationWorkflow:
    """Run read-only technical checks for a configured competition."""

    def __init__(
        self,
        spec_path,
        output_dir="reports/technical_evaluation",
    ):
        self.spec_path = Path(spec_path).expanduser()
        self.engine = TechnicalEvaluationEngine()
        self.report_writer = ReportWriter(output_dir=output_dir)

    @staticmethod
    def _competition_issue_check(spec):
        entries = []
        statuses = []

        for issue in spec.issues:
            item = {
                "category": issue.category,
                "message": issue.message,
                "severity": issue.severity,
                "source": issue.source,
                "resolution_required": issue.resolution_required,
            }
            entries.append(item)

            if issue.severity == "error":
                statuses.append("FAIL")
            elif issue.severity == "warning":
                statuses.append("WARNING")
            else:
                statuses.append("PASS")

        if "FAIL" in statuses:
            status = "FAIL"
        elif "WARNING" in statuses:
            status = "WARNING"
        else:
            status = "PASS"

        issues = [
            {
                "level": item["severity"].upper(),
                "category": item["category"],
                "message": item["message"],
                "source": item["source"],
                "resolution_required": item["resolution_required"],
            }
            for item in entries
            if item["severity"] != "info"
        ]

        return {
            "status": status,
            "items": entries,
            "issues": issues,
        }

    @staticmethod
    def _declared_constraints_check(spec):
        declared = list(spec.constraints)

        if not declared:
            return {
                "status": "PASS",
                "items": [],
                "issues": [],
                "message": "No free-text constraints were declared.",
            }

        return {
            "status": "NOT_CHECKED",
            "items": declared,
            "issues": [{
                "level": "NOT_CHECKED",
                "message": (
                    "Free-text competition constraints are recorded "
                    "for reference and are not interpreted as "
                    "machine-verifiable rules."
                ),
            }],
        }

    @staticmethod
    def _mapping_check(mapping):
        warnings = list(mapping.get("warnings", []))

        return {
            "status": "WARNING" if warnings else "PASS",
            "checks": mapping.get("checks", {}),
            "submission": mapping.get("submission", {}),
            "issues": [
                {
                    "level": "WARNING",
                    "message": warning,
                }
                for warning in warnings
            ],
        }

    def run(self):
        spec = load_competition_spec(self.spec_path)

        mapper = DatasetMapper(spec)
        mapping = mapper.map()

        if not mapping.get("valid", False):
            errors = mapping.get("errors", [])
            details = "\n".join(f"- {error}" for error in errors)
            raise ValueError(
                "Dataset mapping failed. Technical evaluation stopped:\n"
                + details
            )

        train_df = pd.read_csv(
            spec.dataset.train_path,
            low_memory=False,
        )
        test_df = pd.read_csv(
            spec.dataset.test_path,
            low_memory=False,
        )

        metadata = spec.metadata or {}
        technical_metadata = metadata.get("technical_evaluation", {})
        if not isinstance(technical_metadata, dict):
            technical_metadata = {}

        submission_metadata = metadata.get("submission", {})
        if not isinstance(submission_metadata, dict):
            submission_metadata = {}

        feature_roles = mapping.get("feature_roles", {})

        structured_constraints = technical_metadata.get("constraints")
        evidence = technical_metadata.get("evidence", {})

        evaluation = self.engine.evaluate(
            competition_name=spec.name,
            train_df=train_df,
            test_df=test_df,
            feature_columns=mapping["feature_columns"],
            id_column=mapping["id_column"],
            target_column=mapping["target_column"],
            task_type=spec.task_type,
            metric_name=spec.evaluation_metric,
            prediction_type=submission_metadata.get("prediction_type"),
            task_variant=technical_metadata.get("task_variant"),
            evaluator_input_contract=technical_metadata.get(
                "evaluator_input_contract"
            ),
            numerical_columns=feature_roles.get("numerical", []),
            categorical_columns=feature_roles.get("categorical", []),
            ordinal_columns=feature_roles.get("ordinal", []),
            excluded_columns=mapping.get("excluded_columns", []),
            constraints=structured_constraints,
            evidence=evidence,
            submission=None,
            sample_submission=None,
            prediction_columns=(
                [spec.prediction_column]
                if spec.prediction_column
                else None
            ),
            prediction_bounds=technical_metadata.get(
                "prediction_bounds"
            ),
        )

        checks = dict(evaluation.checks)
        checks["dataset_mapping"] = self._mapping_check(mapping)
        checks["competition_issues"] = (
            self._competition_issue_check(spec)
        )
        checks["declared_constraints"] = (
            self._declared_constraints_check(spec)
        )

        evaluation = TechnicalEvaluationResult.from_checks(
            competition_name=spec.name,
            checks=checks,
        )

        report_path = self.report_writer.write(evaluation)

        return TechnicalEvaluationWorkflowResult(
            spec=spec,
            mapping=mapping,
            evaluation_result=evaluation,
            report_path=report_path,
        )
