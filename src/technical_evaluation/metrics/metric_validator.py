from dataclasses import dataclass, asdict


@dataclass
class MetricValidationResult:
    status: str
    metric_name: str
    task_type: str
    expected_prediction_type: str
    actual_prediction_type: str
    issues: list
    task_variant: str = "unknown"
    evaluator_name: str = "unknown"
    expected_evaluator_input_contract: str = "unknown"
    actual_evaluator_input_contract: str = "unknown"

    def to_dict(self):
        return asdict(self)


class MetricCompatibilityValidator:

    def validate(
        self,
        detection,
        task_type,
        prediction_type=None,
        *,
        task_variant=None,
        evaluator_input_contract=None,
    ):
        issues = []
        status = "PASS"

        if detection.status == "UNSUPPORTED":
            issues.append("Metric is not registered.")
            status = "FAIL"

        elif detection.status == "NEEDS_REVIEW":
            issues.append(detection.message)
            status = "WARNING"

        if detection.task_type and task_type != detection.task_type:
            issues.append(
                f"Task mismatch: metric requires '{detection.task_type}', "
                f"competition uses '{task_type}'."
            )
            status = "FAIL"

        detected_variant = getattr(detection, "task_variant", None)

        if (
            task_variant is not None
            and detected_variant is not None
            and task_variant != detected_variant
        ):
            issues.append(
                f"Task variant mismatch: evaluator requires "
                f"'{detected_variant}', competition declares "
                f"'{task_variant}'."
            )
            status = "FAIL"

        expected_prediction = detection.prediction_type
        actual_prediction = prediction_type

        # Legacy compatibility check. This field is retained temporarily
        # for existing callers and will be migrated separately.
        if (
            prediction_type is not None
            and expected_prediction
            and prediction_type != expected_prediction
        ):
            issues.append(
                f"Legacy prediction type mismatch: expected "
                f"'{expected_prediction}', received "
                f"'{prediction_type}'."
            )
            status = "FAIL"

        expected_contract = getattr(
            detection,
            "evaluator_input_contract",
            None,
        )
        actual_contract = evaluator_input_contract

        if (
            evaluator_input_contract is not None
            and expected_contract is not None
            and evaluator_input_contract != expected_contract
        ):
            issues.append(
                f"Evaluator input contract mismatch: expected "
                f"'{expected_contract}', received "
                f"'{evaluator_input_contract}'."
            )
            status = "FAIL"

        if (
            evaluator_input_contract is not None
            and expected_contract is None
        ):
            issues.append(
                "No evaluator input contract is available for this metric."
            )
            status = "WARNING"

        return MetricValidationResult(
            status=status,
            metric_name=(
                detection.resolved_metric or detection.requested_metric
            ),
            task_type=task_type,
            expected_prediction_type=expected_prediction or "unknown",
            actual_prediction_type=actual_prediction or "unknown",
            issues=issues,
            task_variant=detected_variant or "unknown",
            evaluator_name=(
                getattr(detection, "evaluator_name", None) or "unknown"
            ),
            expected_evaluator_input_contract=(
                expected_contract or "unknown"
            ),
            actual_evaluator_input_contract=(
                actual_contract or "unknown"
            ),
        )
