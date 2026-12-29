from dataclasses import dataclass, asdict
from typing import Optional

from src.evaluation.metric_registry import EvaluationMetricRegistry
from src.evaluation.evaluator_registry import EvaluatorRegistry


@dataclass
class MetricDetectionResult:
    requested_metric: str
    resolved_metric: Optional[str]
    task_type: Optional[str]
    prediction_type: Optional[str]
    direction: Optional[str]
    status: str
    message: str
    task_variant: Optional[str] = None
    evaluator_name: Optional[str] = None
    evaluator_input_contract: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class MetricDetector:
    """
    Resolves competition metrics and checks actual evaluator availability.

    MetricRegistry is the source of metric definitions.
    EvaluatorRegistry is the source of calculation implementation metadata.
    """

    def __init__(self, registry=None, evaluator_registry=None):
        self.registry = (
            registry if registry is not None
            else EvaluationMetricRegistry()
        )
        self.evaluator_registry = (
            evaluator_registry if evaluator_registry is not None
            else EvaluatorRegistry()
        )

    def detect(self, metric_name, task_type=None, task_variant=None):
        if not isinstance(metric_name, str) or not metric_name.strip():
            return MetricDetectionResult(
                requested_metric=str(metric_name),
                resolved_metric=None,
                task_type=task_type,
                prediction_type=None,
                direction=None,
                status="NEEDS_REVIEW",
                message="Metric name is missing or invalid.",
                task_variant=task_variant,
            )

        requested = metric_name.strip()

        try:
            definition = self.registry.get(requested)
        except (KeyError, ValueError):
            return MetricDetectionResult(
                requested_metric=requested,
                resolved_metric=None,
                task_type=task_type,
                prediction_type=None,
                direction=None,
                status="UNSUPPORTED",
                message="Metric is not registered.",
                task_variant=task_variant,
            )

        resolved_name = definition.name
        resolved_task = definition.task_type

        if task_type and task_type != resolved_task:
            return MetricDetectionResult(
                requested_metric=requested,
                resolved_metric=resolved_name,
                task_type=resolved_task,
                prediction_type=definition.prediction_type,
                direction=definition.direction,
                status="NEEDS_REVIEW",
                message=(
                    f"Task mismatch: competition declares '{task_type}', "
                    f"but the metric belongs to '{resolved_task}'."
                ),
                task_variant=task_variant,
            )

        candidates = self.evaluator_registry.find_by_metric(
            resolved_name,
            task_type=resolved_task,
            task_variant=task_variant,
        )

        if not candidates:
            return MetricDetectionResult(
                requested_metric=requested,
                resolved_metric=resolved_name,
                task_type=resolved_task,
                prediction_type=definition.prediction_type,
                direction=definition.direction,
                status="NEEDS_REVIEW",
                message=(
                    "Metric is registered, but no matching evaluator "
                    "implementation is available for the declared task "
                    "and variant."
                ),
                task_variant=task_variant,
            )

        if task_variant is None and definition.prediction_type == "class_label":
            # Accuracy and F1 are read as multiclass unless binary is declared.
            candidates = [
                item for item in candidates
                if item.task_variant == "multiclass"
            ] or candidates

        if len(candidates) > 1:
            variants = sorted({
                item.task_variant or "unspecified"
                for item in candidates
            })

            return MetricDetectionResult(
                requested_metric=requested,
                resolved_metric=resolved_name,
                task_type=resolved_task,
                prediction_type=definition.prediction_type,
                direction=definition.direction,
                status="NEEDS_REVIEW",
                message=(
                    "Multiple evaluators support this metric. "
                    f"Specify task_variant. Candidates: {variants}."
                ),
                task_variant=task_variant,
            )

        evaluator = candidates[0]

        return MetricDetectionResult(
            requested_metric=requested,
            resolved_metric=resolved_name,
            task_type=resolved_task,
            prediction_type=definition.prediction_type,
            direction=definition.direction,
            status="SUPPORTED",
            message=(
                "Metric is registered and has a matching evaluator "
                "implementation."
            ),
            task_variant=evaluator.task_variant,
            evaluator_name=evaluator.name,
            evaluator_input_contract=evaluator.input_contract,
        )
