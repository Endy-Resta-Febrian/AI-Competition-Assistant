from __future__ import annotations

from pathlib import Path
from typing import Optional
import json
import os

import numpy as np

from src.evaluation.evaluator_registry import EvaluatorRegistry
from src.evaluation.segmentation_metrics import SegmentationMetrics
from src.evaluation.detection_metrics import DetectionMetrics
from src.technical_evaluation.metrics.metric_detector import MetricDetector
from src.technical_evaluation.metrics.metric_validator import (
    MetricCompatibilityValidator,
)


class VisionEvaluationPipeline:
    """Connects vision predictions to the project's evaluator registries."""

    TASK_ALIASES = {
        "classification": "classification",
        "image_classification": "classification",
        "detection": "detection",
        "object_detection": "detection",
        "segmentation": "segmentation",
        "semantic_segmentation": "segmentation",
    }

    def __init__(
        self,
        evaluator_registry=None,
        metric_detector=None,
        compatibility_validator=None,
    ):
        self.evaluator_registry = evaluator_registry or EvaluatorRegistry()
        self.metric_detector = metric_detector or MetricDetector(
            evaluator_registry=self.evaluator_registry
        )
        self.compatibility_validator = (
            compatibility_validator or MetricCompatibilityValidator()
        )

    @classmethod
    def normalize_task(cls, task_type):
        task = str(task_type).strip().lower()
        normalized = cls.TASK_ALIASES.get(task)
        if normalized is None:
            raise ValueError(f"Unsupported vision task: {task}")
        return normalized

    @staticmethod
    def _to_numpy(value, name):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()

        try:
            return np.asarray(value)
        except Exception as exc:
            raise ValueError(f"{name} cannot be converted to NumPy.") from exc

    @staticmethod
    def _native(value):
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _validate_metric(
        self,
        metric_name,
        task_type,
        prediction_type,
        contract,
        task_variant=None,
    ):
        detection = self.metric_detector.detect(
            metric_name,
            task_type,
            task_variant=task_variant,
        )

        validation = self.compatibility_validator.validate(
            detection,
            task_type,
            prediction_type,
            task_variant=task_variant,
            evaluator_input_contract=contract,
        )

        if validation.status != "PASS":
            raise ValueError(
                "Metric compatibility check failed: "
                + "; ".join(validation.issues)
            )

        return detection, validation

    def evaluate_classification(
        self,
        y_true,
        probabilities,
        class_labels,
        positive_label=None,
        audit_fraction=0.05,
    ):
        y_true = self._to_numpy(y_true, "y_true")
        probabilities = self._to_numpy(probabilities, "probabilities")
        class_labels = [self._native(item) for item in class_labels]

        if y_true.ndim != 1 or len(y_true) == 0:
            raise ValueError("y_true must be a non-empty vector.")

        if probabilities.ndim != 2:
            raise ValueError("probabilities must have shape [N,C].")

        if len(y_true) != probabilities.shape[0]:
            raise ValueError("Target and probability row counts must match.")

        if len(class_labels) != probabilities.shape[1]:
            raise ValueError(
                "class_labels count must match probability columns."
            )

        if len(class_labels) < 2:
            raise ValueError("At least two class labels are required.")

        if len(set(class_labels)) != len(class_labels):
            raise ValueError("class_labels must be unique.")

        if not np.isfinite(probabilities).all():
            raise ValueError("Probabilities must be finite.")

        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Probabilities must be between 0 and 1.")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError("Each probability row must sum to 1.")

        if not all(item in class_labels for item in np.unique(y_true)):
            raise ValueError(
                "class_labels must cover all target classes."
            )

        predicted_indices = np.argmax(probabilities, axis=1)
        predicted_labels = np.asarray(class_labels, dtype=object)[predicted_indices]

        if len(class_labels) == 2:
            if positive_label is None:
                positive_label = class_labels[-1]

            if positive_label not in class_labels:
                raise ValueError("positive_label must be in class_labels.")

            positive_index = class_labels.index(positive_label)
            metric_name = "roc_auc"
            evaluator_name = "binary_classification"
            task_variant = "binary"
            contract = "binary_probability_vector"

            detection, validation = self._validate_metric(
                metric_name,
                "classification",
                "probability",
                contract,
                task_variant,
            )

            evaluator = self.evaluator_registry.get(evaluator_name)
            metrics = evaluator.implementation.calculate(
                y_true,
                probabilities[:, positive_index],
                audit_fraction=audit_fraction,
                positive_label=positive_label,
            )

        else:
            if positive_label is not None:
                raise ValueError(
                    "positive_label applies only to binary classification."
                )

            metric_name = "accuracy"
            evaluator_name = "multiclass_classification"
            task_variant = "multiclass"
            contract = "multiclass_probability_matrix"

            detection, validation = self._validate_metric(
                metric_name,
                "classification",
                "class_label",
                contract,
                task_variant,
            )

            evaluator = self.evaluator_registry.get(evaluator_name)
            metrics = evaluator.implementation.calculate(
                y_true,
                probabilities,
                labels=class_labels,
            )

        return {
            "task_type": "classification",
            "task_variant": task_variant,
            "evaluator_name": evaluator.name,
            "metric_compatibility": validation.to_dict(),
            "class_labels": class_labels,
            "sample_count": int(len(y_true)),
            "predicted_classes": [
                self._native(item) for item in predicted_labels.tolist()
            ],
            "metrics": metrics,
        }

    def evaluate_segmentation(
        self,
        y_true_masks,
        predicted_masks,
        ignore_index=None,
    ):
        y_true = self._to_numpy(y_true_masks, "y_true_masks")
        y_pred = self._to_numpy(predicted_masks, "predicted_masks")

        detection, validation = self._validate_metric(
            "micro_iou",
            "segmentation",
            "mask",
            "segmentation_label_mask",
        )

        evaluator = self.evaluator_registry.get("segmentation")
        metrics = evaluator.implementation.calculate(
            y_true,
            y_pred,
            ignore_index=ignore_index,
        )

        if metrics["valid_pixels"] <= 0:
            raise ValueError("Segmentation evaluation has no valid pixels.")

        return {
            "task_type": "segmentation",
            "evaluator_name": evaluator.name,
            "metric_compatibility": validation.to_dict(),
            "sample_count": int(y_true.shape[0]) if y_true.ndim == 3 else 1,
            "mask_shape": list(y_true.shape),
            "ignore_index": ignore_index,
            "metrics": metrics,
        }

    def evaluate_detection(
        self,
        y_true_targets,
        predictions,
        iou_threshold=0.5,
        score_threshold=0.5,
        class_ids=None,
    ):
        detection, validation = self._validate_metric(
            "mean_average_precision_at_iou",
            "detection",
            "detection_predictions",
            "detection_boxes_scores_labels",
        )

        evaluator = self.evaluator_registry.get("object_detection")
        metrics = evaluator.implementation.calculate(
            y_true_targets,
            predictions,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
            class_ids=class_ids,
        )

        return {
            "task_type": "detection",
            "evaluator_name": evaluator.name,
            "metric_compatibility": validation.to_dict(),
            "sample_count": int(len(y_true_targets)),
            "metrics": metrics,
        }

    def evaluate(
        self,
        task_type,
        y_true,
        predictions,
        **kwargs,
    ):
        task = self.normalize_task(task_type)

        if not isinstance(predictions, dict):
            raise TypeError(
                "predictions must be the dictionary returned by predict_batch."
            )

        if task == "classification":
            if "probabilities" not in predictions:
                raise ValueError(
                    "Classification predictions require 'probabilities'."
                )
            return self.evaluate_classification(
                y_true,
                predictions["probabilities"],
                **kwargs,
            )

        if task == "segmentation":
            if "predicted_masks" not in predictions:
                raise ValueError(
                    "Segmentation predictions require 'predicted_masks'."
                )
            return self.evaluate_segmentation(
                y_true,
                predictions["predicted_masks"],
                **kwargs,
            )

        if "predictions" not in predictions:
            raise ValueError(
                "Detection predictions require 'predictions'."
            )

        return self.evaluate_detection(
            y_true,
            predictions["predictions"],
            **kwargs,
        )

    @staticmethod
    def _json_safe(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if hasattr(value, "detach"):
            return value.detach().cpu().tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {
                str(key): VisionEvaluationPipeline._json_safe(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                VisionEvaluationPipeline._json_safe(item)
                for item in value
            ]
        return value

    def save_report(self, evaluation_result, output_path, metadata=None):
        if not isinstance(evaluation_result, dict):
            raise TypeError("evaluation_result must be a dictionary.")

        payload = {
            "format_version": 1,
            "evaluation": evaluation_result,
            "metadata": metadata or {},
        }
        payload = self._json_safe(payload)

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")

        try:
            temporary.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

        return path
