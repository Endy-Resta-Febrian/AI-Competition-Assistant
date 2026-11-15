import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.evaluation.detection_metrics import DetectionMetrics
from src.evaluation.evaluator_registry import EvaluatorRegistry
from src.evaluation.metric_registry import EvaluationMetricRegistry
from src.technical_evaluation.metrics.metric_detector import MetricDetector
from src.technical_evaluation.metrics.metric_validator import (
    MetricCompatibilityValidator,
)
from src.vision.evaluation_pipeline import VisionEvaluationPipeline


class TestDetectionMetrics(unittest.TestCase):
    def setUp(self):
        self.targets = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1], dtype=np.int64),
        }]
        self.predictions = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1], dtype=np.int64),
            "scores": np.array([0.95], dtype=float),
        }]

    def test_perfect_detection(self):
        result = DetectionMetrics.calculate(
            self.targets,
            self.predictions,
        )
        self.assertAlmostEqual(result["mean_average_precision_at_iou"], 1.0)
        self.assertAlmostEqual(result["precision_at_iou"], 1.0)
        self.assertAlmostEqual(result["recall_at_iou"], 1.0)
        self.assertAlmostEqual(result["f1_at_iou"], 1.0)
        self.assertAlmostEqual(result["mean_matched_iou"], 1.0)

    def test_iou_threshold_changes_matching(self):
        shifted = [{
            "boxes": np.array([[0, 0, 5, 10]], dtype=float),
            "labels": np.array([1], dtype=np.int64),
            "scores": np.array([0.9]),
        }]
        result = DetectionMetrics.calculate(
            self.targets,
            shifted,
            iou_threshold=0.75,
        )
        self.assertEqual(result["true_positives"], 0)
        self.assertEqual(result["false_negatives"], 1)

    def test_score_threshold_filters_precision_recall_predictions(self):
        low_score = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1], dtype=np.int64),
            "scores": np.array([0.2]),
        }]
        result = DetectionMetrics.calculate(
            self.targets,
            low_score,
            score_threshold=0.5,
        )
        self.assertEqual(result["true_positives"], 0)
        self.assertEqual(result["total_predictions"], 0)
        # AP uses ranked predictions independently of the operating threshold.
        self.assertAlmostEqual(
            result["mean_average_precision_at_iou"],
            1.0,
        )

    def test_duplicate_prediction_is_false_positive(self):
        duplicate = [{
            "boxes": np.array([
                [0, 0, 10, 10],
                [0, 0, 10, 10],
            ], dtype=float),
            "labels": np.array([1, 1], dtype=np.int64),
            "scores": np.array([0.95, 0.90]),
        }]
        result = DetectionMetrics.calculate(self.targets, duplicate)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertAlmostEqual(result["precision_at_iou"], 0.5)

    def test_class_aware_matching(self):
        wrong_class = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([2], dtype=np.int64),
            "scores": np.array([0.99]),
        }]
        result = DetectionMetrics.calculate(self.targets, wrong_class)
        self.assertEqual(result["true_positives"], 0)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)

    def test_empty_predictions(self):
        empty = [{
            "boxes": np.empty((0, 4), dtype=float),
            "labels": np.empty((0,), dtype=np.int64),
            "scores": np.empty((0,), dtype=float),
        }]
        result = DetectionMetrics.calculate(self.targets, empty)
        self.assertEqual(result["mean_average_precision_at_iou"], 0.0)
        self.assertEqual(result["recall_at_iou"], 0.0)

    def test_explicit_classes_support_empty_ground_truth(self):
        empty_target = [{
            "boxes": np.empty((0, 4), dtype=float),
            "labels": np.empty((0,), dtype=np.int64),
        }]
        prediction = [{
            "boxes": np.array([[0, 0, 5, 5]], dtype=float),
            "labels": np.array([1], dtype=np.int64),
            "scores": np.array([0.9]),
        }]
        result = DetectionMetrics.calculate(
            empty_target,
            prediction,
            class_ids=[1],
        )
        self.assertEqual(result["total_ground_truth"], 0)
        self.assertEqual(result["mean_average_precision_at_iou"], 0.0)

    def test_torch_tensors_are_supported(self):
        target = [{
            "boxes": torch.tensor([[0., 0., 10., 10.]]),
            "labels": torch.tensor([1]),
        }]
        prediction = [{
            "boxes": torch.tensor([[0., 0., 10., 10.]]),
            "labels": torch.tensor([1]),
            "scores": torch.tensor([0.9]),
        }]
        result = DetectionMetrics.calculate(target, prediction)
        self.assertAlmostEqual(result["mean_average_precision_at_iou"], 1.0)

    def test_invalid_iou_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(
                self.targets,
                self.predictions,
                iou_threshold=0,
            )

    def test_invalid_score_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(
                self.targets,
                self.predictions,
                score_threshold=1.5,
            )

    def test_invalid_box_shape_is_rejected(self):
        bad = [{
            "boxes": np.array([[0, 0, 1]], dtype=float),
            "labels": np.array([1]),
        }]
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(bad, self.predictions)

    def test_invalid_box_coordinates_are_rejected(self):
        bad = [{
            "boxes": np.array([[0, 0, 0, 10]], dtype=float),
            "labels": np.array([1]),
        }]
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(bad, self.predictions)

    def test_invalid_prediction_score_is_rejected(self):
        bad = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1]),
            "scores": np.array([1.5]),
        }]
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(self.targets, bad)

    def test_detection_image_counts_must_match(self):
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(self.targets, [])

    def test_background_class_is_rejected(self):
        bad = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([0]),
        }]
        with self.assertRaises(ValueError):
            DetectionMetrics.calculate(bad, self.predictions)


class TestVisionEvaluationPipeline(unittest.TestCase):
    def setUp(self):
        self.pipeline = VisionEvaluationPipeline()

    def test_registry_contains_detection_metric_family(self):
        registry = EvaluationMetricRegistry()
        names = {item.name for item in registry.list_metrics("detection")}
        self.assertIn("mean_average_precision_at_iou", names)
        self.assertIn("precision_at_iou", names)
        self.assertIn("recall_at_iou", names)

    def test_metric_detector_recognizes_detection_metric(self):
        result = MetricDetector().detect(
            "mean_average_precision_at_iou",
            "detection",
        )
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.evaluator_name, "object_detection")
        self.assertEqual(
            result.evaluator_input_contract,
            "detection_boxes_scores_labels",
        )

    def test_detection_compatibility_passes(self):
        detection = MetricDetector().detect(
            "mean_average_precision_at_iou",
            "detection",
        )
        result = MetricCompatibilityValidator().validate(
            detection,
            "detection",
            "detection_predictions",
            evaluator_input_contract="detection_boxes_scores_labels",
        )
        self.assertEqual(result.status, "PASS")

    def test_binary_classification_integration(self):
        y_true = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1],
            [0.1, 0.9],
            [0.8, 0.2],
            [0.2, 0.8],
        ])
        result = self.pipeline.evaluate_classification(
            y_true,
            probabilities,
            class_labels=[0, 1],
            audit_fraction=0.25,
        )
        self.assertEqual(result["task_variant"], "binary")
        self.assertEqual(result["evaluator_name"], "binary_classification")
        self.assertAlmostEqual(result["metrics"]["roc_auc"], 1.0)
        self.assertEqual(result["metric_compatibility"]["status"], "PASS")

    def test_multiclass_classification_integration(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        probabilities = np.array([
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])
        result = self.pipeline.evaluate_classification(
            y_true,
            probabilities,
            class_labels=[0, 1, 2],
        )
        self.assertEqual(result["task_variant"], "multiclass")
        self.assertEqual(result["metrics"]["accuracy"], 1.0)
        self.assertEqual(result["metrics"]["macro_f1"], 1.0)

        compatibility = result["metric_compatibility"]
        self.assertEqual(compatibility["status"], "PASS")
        self.assertEqual(
            compatibility["expected_prediction_type"],
            "class_label",
        )
        self.assertEqual(
            compatibility["expected_evaluator_input_contract"],
            "multiclass_probability_matrix",
        )
        self.assertEqual(
            compatibility["actual_evaluator_input_contract"],
            "multiclass_probability_matrix",
        )

    def test_binary_classification_string_labels(self):
        result = self.pipeline.evaluate_classification(
            ["safe", "fraud", "safe", "fraud"],
            [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]],
            class_labels=["safe", "fraud"],
            positive_label="fraud",
            audit_fraction=0.25,
        )
        self.assertEqual(result["metrics"]["positive_label"], "fraud")

    def test_classification_requires_explicit_class_order(self):
        with self.assertRaises(TypeError):
            self.pipeline.evaluate_classification(
                [0, 1],
                [[0.8, 0.2], [0.2, 0.8]],
            )

    def test_classification_rejects_probability_sum_error(self):
        with self.assertRaises(ValueError):
            self.pipeline.evaluate_classification(
                [0, 1],
                [[0.8, 0.3], [0.2, 0.8]],
                class_labels=[0, 1],
            )

    def test_segmentation_integration(self):
        masks = np.array([
            [[0, 1], [1, 0]],
            [[1, 1], [0, 0]],
        ])
        result = self.pipeline.evaluate_segmentation(
            masks,
            masks.copy(),
        )
        self.assertEqual(result["metrics"]["micro_iou"], 1.0)
        self.assertEqual(result["metric_compatibility"]["status"], "PASS")

    def test_segmentation_ignore_index_integration(self):
        true = np.array([[[0, 1, 255]]])
        pred = np.array([[[0, 2, 1]]])
        result = self.pipeline.evaluate_segmentation(
            true,
            pred,
            ignore_index=255,
        )
        self.assertAlmostEqual(result["metrics"]["micro_iou"], 1 / 3)
        self.assertEqual(result["metrics"]["ignored_pixels"], 1)

    def test_detection_integration(self):
        targets = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1]),
        }]
        predictions = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1]),
            "scores": np.array([0.95]),
        }]
        result = self.pipeline.evaluate_detection(targets, predictions)
        self.assertEqual(result["evaluator_name"], "object_detection")
        self.assertEqual(result["metric_compatibility"]["status"], "PASS")
        self.assertAlmostEqual(
            result["metrics"]["mean_average_precision_at_iou"],
            1.0,
        )

    def test_generic_evaluate_classification_inference_output(self):
        output = {
            "probabilities": torch.tensor([
                [0.9, 0.1],
                [0.1, 0.9],
                [0.8, 0.2],
                [0.2, 0.8],
            ]),
        }
        result = self.pipeline.evaluate(
            "classification",
            torch.tensor([0, 1, 0, 1]),
            output,
            class_labels=[0, 1],
            audit_fraction=0.25,
        )
        self.assertEqual(result["task_type"], "classification")

    def test_generic_evaluate_segmentation_inference_output(self):
        masks = torch.tensor([[[0, 1], [1, 0]]])
        result = self.pipeline.evaluate(
            "segmentation",
            masks,
            {"predicted_masks": masks.clone()},
        )
        self.assertEqual(result["metrics"]["micro_iou"], 1.0)

    def test_generic_evaluate_detection_inference_output(self):
        targets = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1]),
        }]
        predictions = [{
            "boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "labels": np.array([1]),
            "scores": np.array([0.95]),
        }]
        result = self.pipeline.evaluate(
            "detection",
            targets,
            {"predictions": predictions},
        )
        self.assertEqual(result["task_type"], "detection")

    def test_json_report_export(self):
        result = self.pipeline.evaluate_segmentation(
            np.array([[0, 1], [1, 0]]),
            np.array([[0, 1], [1, 0]]),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.json"
            saved = self.pipeline.save_report(
                result,
                path,
                metadata={"model_id": "tiny_unet"},
            )
            self.assertTrue(saved.is_file())
            payload = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["model_id"], "tiny_unet")
            self.assertEqual(
                payload["evaluation"]["metrics"]["micro_iou"],
                1.0,
            )

    def test_metric_registry_rejects_detection_metric_for_wrong_task(self):
        registry = EvaluationMetricRegistry()
        with self.assertRaises(ValueError):
            registry.validate(
                "mean_average_precision_at_iou",
                task_type="segmentation",
            )


if __name__ == "__main__":
    unittest.main()
