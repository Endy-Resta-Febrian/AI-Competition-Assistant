from dataclasses import dataclass
from typing import FrozenSet, Optional, Type

from src.evaluation.classification_metrics import ClassificationMetrics
from src.evaluation.multiclass_metrics import MulticlassMetrics
from src.evaluation.regression_metrics import RegressionMetrics
from src.evaluation.segmentation_metrics import SegmentationMetrics
from src.evaluation.detection_metrics import DetectionMetrics


@dataclass(frozen=True)
class EvaluatorDefinition:
    name: str
    task_type: str
    input_contract: str
    supported_metrics: FrozenSet[str]
    implementation: Type
    task_variant: Optional[str] = None
    modality: str = "agnostic"
    description: str = ""

    def __post_init__(self):
        for field_name in ("name", "task_type", "input_contract", "modality"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Evaluator {field_name} must be non-empty.")

        if self.task_variant is not None:
            if (
                not isinstance(self.task_variant, str)
                or not self.task_variant.strip()
            ):
                raise ValueError(
                    "Evaluator task_variant must be None or non-empty."
                )

        if not isinstance(self.supported_metrics, (set, frozenset)):
            raise TypeError("supported_metrics must be a set or frozenset.")

        if not self.supported_metrics:
            raise ValueError("Evaluator must support at least one metric.")

        if any(
            not isinstance(metric, str) or not metric.strip()
            for metric in self.supported_metrics
        ):
            raise ValueError("Supported metric names must be non-empty strings.")

        if not callable(getattr(self.implementation, "calculate", None)):
            raise ValueError(
                "Evaluator implementation must expose a callable calculate method."
            )


class EvaluatorRegistry:

    def __init__(self, include_defaults=True):
        self._evaluators = {}

        if include_defaults:
            self._register_defaults()

    @staticmethod
    def _normalize(name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Name must be non-empty.")

        return "".join(
            character.lower()
            for character in name.strip()
            if character.isalnum()
        )

    def register(self, definition):
        if not isinstance(definition, EvaluatorDefinition):
            raise TypeError(
                "definition must be an EvaluatorDefinition instance."
            )

        key = self._normalize(definition.name)

        if key in self._evaluators:
            raise ValueError(
                f"Evaluator already registered: {definition.name}"
            )

        self._evaluators[key] = definition
        return definition

    def get(self, name):
        key = self._normalize(name)

        if key not in self._evaluators:
            raise ValueError(f"Unknown evaluator: {name}")

        return self._evaluators[key]

    def list_evaluators(
        self,
        task_type=None,
        task_variant=None,
        modality=None,
    ):
        definitions = list(self._evaluators.values())

        if task_type is not None:
            definitions = [
                item for item in definitions
                if item.task_type == task_type
            ]

        if task_variant is not None:
            definitions = [
                item for item in definitions
                if item.task_variant == task_variant
            ]

        if modality is not None:
            definitions = [
                item for item in definitions
                if item.modality in {modality, "agnostic"}
            ]

        return sorted(definitions, key=lambda item: item.name)

    def find_by_metric(
        self,
        metric_name,
        task_type=None,
        task_variant=None,
    ):
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError("Metric name must be non-empty.")

        normalized_metric = metric_name.strip().lower()

        return [
            evaluator
            for evaluator in self._evaluators.values()
            if normalized_metric in evaluator.supported_metrics
            and (
                task_type is None
                or evaluator.task_type == task_type
            )
            and (
                task_variant is None
                or evaluator.task_variant == task_variant
            )
        ]

    def supports_metric(
        self,
        metric_name,
        task_type=None,
        task_variant=None,
    ):
        return bool(
            self.find_by_metric(
                metric_name,
                task_type=task_type,
                task_variant=task_variant,
            )
        )

    def _register_defaults(self):
        self.register(EvaluatorDefinition(
            name="binary_classification",
            task_type="classification",
            task_variant="binary",
            input_contract="binary_probability_vector",
            supported_metrics=frozenset({
                "normalized_recall_at_k",
                "precision_at_k",
                "recall_at_k",
                "lift_at_k",
                "average_precision",
                "roc_auc",
                "brier_score",
                "log_loss",
                "accuracy",
                "f1",
                "macro_f1",
                "micro_f1",
                "weighted_f1",
            }),
            implementation=ClassificationMetrics,
            description=(
                "Calculates binary classification metrics from "
                "positive-class probabilities."
            ),
        ))

        self.register(EvaluatorDefinition(
            name="multiclass_classification",
            task_type="classification",
            task_variant="multiclass",
            input_contract="multiclass_probability_matrix",
            supported_metrics=frozenset({
                "accuracy",
                "macro_f1",
                "micro_f1",
                "weighted_f1",
                "log_loss",
            }),
            implementation=MulticlassMetrics,
            description=(
                "Calculates multiclass metrics from a probability matrix "
                "and explicit class labels."
            ),
        ))

        self.register(EvaluatorDefinition(
            name="regression",
            task_type="regression",
            task_variant=None,
            input_contract="regression_prediction_vector",
            supported_metrics=frozenset({
                "mae",
                "mse",
                "rmse",
                "r2",
                "adjusted_r2",
                "mape",
            }),
            implementation=RegressionMetrics,
            description=(
                "Calculates regression metrics from actual and predicted "
                "numeric values."
            ),
        ))

        self.register(EvaluatorDefinition(
            name="segmentation",
            task_type="segmentation",
            task_variant=None,
            input_contract="segmentation_label_mask",
            supported_metrics=frozenset({"micro_iou"}),
            implementation=SegmentationMetrics,
            modality="image",
            description=(
                "Calculates micro IoU from segmentation label masks."
            ),
        ))

        self.register(EvaluatorDefinition(
            name="object_detection",
            task_type="detection",
            task_variant=None,
            input_contract="detection_boxes_scores_labels",
            supported_metrics=frozenset({
                "mean_average_precision_at_iou",
                "precision_at_iou",
                "recall_at_iou",
                "f1_at_iou",
                "mean_matched_iou",
            }),
            implementation=DetectionMetrics,
            modality="image",
            description=(
                "Calculates class-aware detection metrics from ground-truth "
                "and predicted bounding boxes, labels, and confidence scores."
            ),
        ))