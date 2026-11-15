from src.technical_evaluation.result import TechnicalEvaluationResult
from src.dataset.schema_profiler import UniversalSchemaProfiler

from src.technical_evaluation.metrics.metric_detector import MetricDetector
from src.technical_evaluation.metrics.metric_validator import (
    MetricCompatibilityValidator,
)

from src.technical_evaluation.validators.dataset_integrity import (
    DatasetIntegrityValidator,
)
from src.technical_evaluation.validators.feature_validator import (
    FeatureValidator,
)
from src.technical_evaluation.validators.leakage_detector import (
    LeakageDetector,
)
from src.technical_evaluation.validators.submission_validator import (
    SubmissionValidator,
)
from src.technical_evaluation.validators.constraint_validator import (
    ConstraintValidator,
)


class TechnicalEvaluationEngine:
    """
    Coordinates competition technical checks.

    The engine is read-only and receives datasets/configuration explicitly.
    It does not train models or modify source datasets.
    """

    def __init__(self):
        self.metric_detector = MetricDetector()
        self.metric_validator = MetricCompatibilityValidator()
        self.dataset_validator = DatasetIntegrityValidator()
        self.feature_validator = FeatureValidator()
        self.leakage_detector = LeakageDetector()
        self.submission_validator = SubmissionValidator()
        self.constraint_validator = ConstraintValidator()

    def evaluate(
        self,
        competition_name,
        train_df,
        test_df=None,
        feature_columns=None,
        id_column=None,
        target_column=None,
        task_type=None,
        metric_name=None,
        prediction_type=None,
        task_variant=None,
        evaluator_input_contract=None,
        numerical_columns=None,
        categorical_columns=None,
        ordinal_columns=None,
        excluded_columns=None,
        constraints=None,
        evidence=None,
        submission=None,
        sample_submission=None,
        prediction_columns=None,
        prediction_bounds=None,
    ):
        checks = {}

        feature_columns = feature_columns or []

        # 1. Dataset integrity.
        checks["dataset_integrity"] = self.dataset_validator.validate(
            train_df=train_df,
            test_df=test_df,
            id_column=id_column,
            target_column=target_column,
            task_type=task_type,
        )

        # 2. Universal schema profiling.
        # Explicit declarations take precedence over automatic inference.
        declared_schema_roles = {}
        conflicting_schema_roles = set()

        role_declarations = (
            ("numerical", numerical_columns or []),
            ("categorical", categorical_columns or []),
            ("ordinal", ordinal_columns or []),
        )

        for role, columns in role_declarations:
            for column in columns:
                previous_role = declared_schema_roles.get(column)

                if previous_role is not None and previous_role != role:
                    conflicting_schema_roles.add(column)
                else:
                    declared_schema_roles[column] = role

        # Do not arbitrarily choose between conflicting declarations.
        for column in conflicting_schema_roles:
            declared_schema_roles.pop(column, None)

        if id_column is not None:
            declared_schema_roles[id_column] = "identifier"

        unresolved_feature_columns = []

        try:
            schema_profile = UniversalSchemaProfiler(train_df).profile(
                target_column=target_column,
                declared_roles=declared_schema_roles,
            )

            unknown_columns = [
                column["column"]
                for column in schema_profile["columns"]
                if column["semantic_role"] == "unknown"
            ]

            selected_features = set(feature_columns)

            unresolved_feature_columns = sorted(
                column
                for column in unknown_columns
                if column in selected_features
            )

            profiling_issues = []
            profiling_status = "PASS"

            if unresolved_feature_columns:
                profiling_status = "WARNING"
                profiling_issues.append({
                    "level": "WARNING",
                    "message": (
                        "Semantic roles require explicit review for "
                        f"selected features: {unresolved_feature_columns}"
                    ),
                })

            checks["schema_profiling"] = {
                "status": profiling_status,
                "schema_version": schema_profile["schema_version"],
                "shape": schema_profile["shape"],
                "columns": schema_profile["columns"],
                "unknown_columns": unknown_columns,
                "unresolved_feature_columns": unresolved_feature_columns,
                "conflicting_declarations": sorted(
                    conflicting_schema_roles
                ),
                "issues": profiling_issues,
            }

        except (TypeError, ValueError) as exc:
            checks["schema_profiling"] = {
                "status": "NOT_CHECKED",
                "issues": [{
                    "level": "NOT_CHECKED",
                    "message": f"Schema profiling could not run: {exc}",
                }],
            }

        # 2. Feature declarations and roles.
        checks["feature_validation"] = self.feature_validator.validate(
            df=train_df,
            feature_columns=feature_columns,
            id_column=id_column,
            target_column=target_column,
            numerical_columns=numerical_columns,
            categorical_columns=categorical_columns,
            ordinal_columns=ordinal_columns,
            excluded_columns=excluded_columns,
            unresolved_columns=unresolved_feature_columns,
        )

        # 3. Potential data leakage.
        checks["leakage_detection"] = self.leakage_detector.detect(
            train_df=train_df,
            test_df=test_df,
            feature_columns=feature_columns,
            id_column=id_column,
            target_column=target_column,
        )

        # 4. Metric detection and compatibility.
        if metric_name and task_type:
            detection = self.metric_detector.detect(
                metric_name=metric_name,
                task_type=task_type,
                task_variant=task_variant,
            )

            detection_report = detection.to_dict()

            status_mapping = {
                "SUPPORTED": "PASS",
                "NEEDS_REVIEW": "WARNING",
                "UNSUPPORTED": "FAIL",
            }

            original_status = detection_report["status"]
            normalized_status = status_mapping[original_status]

            detection_report["detector_status"] = original_status
            detection_report["status"] = normalized_status
            detection_report["issues"] = []

            if normalized_status != "PASS":
                detection_report["issues"].append({
                    "level": normalized_status,
                    "message": detection_report["message"],
                })

            checks["metric_detection"] = detection_report

            if any(value is not None for value in (
                prediction_type,
                task_variant,
                evaluator_input_contract,
            )):
                validation = self.metric_validator.validate(
                    detection=detection,
                    task_type=task_type,
                    prediction_type=prediction_type,
                    task_variant=task_variant,
                    evaluator_input_contract=evaluator_input_contract,
                )
                checks["metric_compatibility"] = validation.to_dict()
            else:
                checks["metric_compatibility"] = {
                    "status": "NOT_CHECKED",
                    "issues": [{
                        "level": "NOT_CHECKED",
                        "message": (
                            "No prediction compatibility metadata "
                            "was provided."
                        ),
                    }],
                }
        else:
            checks["metric_detection"] = {
                "status": "NOT_CHECKED",
                "issues": [{
                    "level": "NOT_CHECKED",
                    "message": "Metric name or task type was not provided.",
                }],
            }

        # 5. Competition constraints.
        if constraints is not None:
            checks["constraint_validation"] = (
                self.constraint_validator.validate(
                    constraints=constraints,
                    evidence=evidence,
                )
            )
        else:
            checks["constraint_validation"] = {
                "status": "NOT_CHECKED",
                "issues": [{
                    "level": "NOT_CHECKED",
                    "message": "Competition constraints were not provided.",
                }],
            }

        # 6. Submission validation.
        if submission is not None and sample_submission is not None:
            checks["submission_validation"] = (
                self.submission_validator.validate(
                    submission=submission,
                    sample_submission=sample_submission,
                    test_df=test_df,
                    id_column=id_column,
                    prediction_columns=prediction_columns,
                    prediction_bounds=prediction_bounds,
                )
            )
        else:
            checks["submission_validation"] = {
                "status": "NOT_CHECKED",
                "issues": [{
                    "level": "NOT_CHECKED",
                    "message": (
                        "Submission or sample submission was not provided."
                    ),
                }],
            }

        return TechnicalEvaluationResult.from_checks(
            competition_name=competition_name,
            checks=checks,
        )
