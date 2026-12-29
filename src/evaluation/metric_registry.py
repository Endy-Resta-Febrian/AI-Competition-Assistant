from dataclasses import dataclass, field
from typing import FrozenSet


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    task_type: str
    direction: str
    prediction_type: str
    aliases: tuple = ()
    parameters: FrozenSet[str] = field(
        default_factory=frozenset
    )
    description: str = ""

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Metric name must be a non-empty string.")

        if self.task_type not in {"classification", "regression", "segmentation", "detection"}:
            raise ValueError("Unsupported metric task_type.")

        if self.direction not in {"maximize", "minimize"}:
            raise ValueError("Metric direction must be maximize or minimize.")

        if not self.prediction_type:
            raise ValueError("prediction_type must not be empty.")

        if any(not isinstance(alias, str) or not alias.strip()
               for alias in self.aliases):
            raise ValueError("Metric aliases must be non-empty strings.")


class EvaluationMetricRegistry:

    def __init__(self, include_defaults=True):
        self._metrics = {}
        self._aliases = {}

        if include_defaults:
            self._register_defaults()

    @staticmethod
    def _normalize(name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Metric name must be a non-empty string.")

        return "".join(
            character.lower()
            for character in name.strip()
            if character.isalnum()
        )

    def register(self, definition):
        if not isinstance(definition, MetricDefinition):
            raise TypeError(
                "definition must be a MetricDefinition instance."
            )

        canonical = self._normalize(definition.name)

        if canonical in self._aliases or canonical in self._metrics:
            raise ValueError(
                f"Metric name or alias already registered: {definition.name}"
            )

        names = (definition.name,) + tuple(definition.aliases)
        normalized_names = [self._normalize(name) for name in names]

        if len(set(normalized_names)) != len(normalized_names):
            raise ValueError(
                "A metric cannot contain duplicate names or aliases."
            )

        for normalized in normalized_names:
            if normalized in self._metrics or normalized in self._aliases:
                raise ValueError(
                    f"Metric name or alias already registered: {normalized}"
                )

        self._metrics[canonical] = definition

        for alias in definition.aliases:
            self._aliases[self._normalize(alias)] = canonical

        return definition

    def get(self, name):
        normalized = self._normalize(name)
        canonical = self._aliases.get(normalized, normalized)

        if canonical not in self._metrics:
            raise ValueError(f"Unsupported evaluation metric: {name}")

        return self._metrics[canonical]

    def resolve(self, name):
        return self.get(name).name

    def validate(self, name, task_type=None):
        definition = self.get(name)

        if task_type is not None and definition.task_type != task_type:
            raise ValueError(
                f"Metric '{definition.name}' is for "
                f"'{definition.task_type}', not '{task_type}'."
            )

        return definition

    def list_metrics(self, task_type=None):
        if task_type is not None and task_type not in {
            "classification", "regression", "segmentation", "detection"
        }:
            raise ValueError(f"Unsupported task_type: {task_type}")

        definitions = list(self._metrics.values())

        if task_type is not None:
            definitions = [
                item for item in definitions
                if item.task_type == task_type
            ]

        return sorted(definitions, key=lambda item: item.name)

    def _register_defaults(self):
        classification_metrics = [
            ("normalized_recall_at_k", "maximize", ("NormalizedRecall@5%",),
             {"audit_fraction", "positive_label"}),
            ("precision_at_k", "maximize", (), {"audit_fraction", "positive_label"}),
            ("recall_at_k", "maximize", (), {"audit_fraction", "positive_label"}),
            ("lift_at_k", "maximize", (), {"audit_fraction", "positive_label"}),
            ("average_precision", "maximize", ("pr_auc",), {"positive_label"}),
            ("roc_auc", "maximize", (), {"positive_label"}),
            ("brier_score", "minimize", (), {"positive_label"}),
            ("log_loss", "minimize", (), {"positive_label"}),
        ]

        for name, direction, aliases, parameters in classification_metrics:
            self.register(MetricDefinition(
                name=name,
                task_type="classification",
                direction=direction,
                prediction_type="probability",
                aliases=aliases,
                parameters=frozenset(parameters),
            ))

        regression_metrics = [
            ("mae", "minimize", ()),
            ("mse", "minimize", ()),
            ("rmse", "minimize", ()),
            ("r2", "maximize", ()),
            ("adjusted_r2", "maximize", (), ("feature_count",)),
            ("mape", "minimize", ()),
        ]

        for item in regression_metrics:
            name, direction, aliases = item[:3]
            parameters = item[3] if len(item) == 4 else ()

            self.register(MetricDefinition(
                name=name,
                task_type="regression",
                direction=direction,
                prediction_type="prediction",
                aliases=aliases,
                parameters=frozenset(parameters),
            ))

        self.register(MetricDefinition(
            name="macro_f1",
            task_type="classification",
            direction="maximize",
            prediction_type="class_label",
            aliases=("macro_f1_score", "f1_macro"),
            parameters=frozenset({"labels", "zero_division"}),
            description="Unweighted mean of per-class F1 scores.",
        ))

        self.register(MetricDefinition(
            name="f1",
            task_type="classification",
            direction="maximize",
            prediction_type="class_label",
            aliases=("f1_score", "binary_f1"),
            parameters=frozenset({"positive_label"}),
            description="F1 score of the positive class.",
        ))

        for name, description in [
            (
                "accuracy",
                "Fraction of correctly classified samples.",
            ),
            (
                "micro_f1",
                "F1 score calculated globally across classes.",
            ),
            (
                "weighted_f1",
                "F1 score averaged using class support weights.",
            ),
        ]:
            self.register(MetricDefinition(
                name=name,
                task_type="classification",
                direction="maximize",
                prediction_type="class_label",
                description=description,
            ))

        self.register(MetricDefinition(
            name="ks_statistic",
            task_type="classification",
            direction="maximize",
            prediction_type="probability",
            aliases=("ks", "kolmogorov_smirnov"),
            parameters=frozenset({"positive_label"}),
            description="Maximum separation between two class score distributions.",
        ))

        self.register(MetricDefinition(
            name="micro_iou",
            task_type="segmentation",
            direction="maximize",
            prediction_type="mask",
            aliases=("iou", "intersection_over_union"),
            parameters=frozenset({"ignore_index"}),
            description="Global intersection over union across evaluated pixels.",
        ))

        detection_metrics = [
            (
                "mean_average_precision_at_iou",
                "Mean average precision at one explicitly configured IoU threshold.",
                ("map_at_iou",),
            ),
            (
                "precision_at_iou",
                "Detection precision at the configured score and IoU thresholds.",
                (),
            ),
            (
                "recall_at_iou",
                "Detection recall at the configured score and IoU thresholds.",
                (),
            ),
            (
                "f1_at_iou",
                "Detection F1 at the configured score and IoU thresholds.",
                (),
            ),
            (
                "mean_matched_iou",
                "Mean IoU among matched true-positive detections.",
                (),
            ),
        ]

        for name, description, aliases in detection_metrics:
            self.register(MetricDefinition(
                name=name,
                task_type="detection",
                direction="maximize",
                prediction_type="detection_predictions",
                aliases=aliases,
                parameters=frozenset({
                    "iou_threshold",
                    "score_threshold",
                    "class_ids",
                }),
                description=description,
            ))
