import unittest
import numpy as np

from src.evaluation.segmentation_metrics import SegmentationMetrics
from src.evaluation.evaluator_registry import EvaluatorRegistry


class TestSegmentationMetrics(unittest.TestCase):

    def test_identical_masks_return_one(self):
        mask = np.array([[0, 1], [1, 0]])
        result = SegmentationMetrics.calculate(mask, mask.copy())

        self.assertEqual(result["micro_iou"], 1.0)

    def test_binary_micro_iou(self):
        true = np.array([[0, 0, 1, 1]])
        pred = np.array([[0, 1, 1, 1]])

        result = SegmentationMetrics.calculate(true, pred)

        self.assertAlmostEqual(result["micro_iou"], 3 / 5)

    def test_multiclass_micro_iou(self):
        true = np.array([[0, 1], [2, 2]])
        pred = np.array([[0, 1], [1, 2]])

        result = SegmentationMetrics.calculate(true, pred)

        self.assertAlmostEqual(result["micro_iou"], 3 / 5)

    def test_batch_masks_are_supported(self):
        true = np.array([
            [[0, 1], [1, 0]],
            [[1, 1], [0, 0]],
        ])

        result = SegmentationMetrics.calculate(true, true.copy())

        self.assertEqual(result["micro_iou"], 1.0)
        self.assertEqual(result["valid_pixels"], 8)

    def test_ignore_index_is_excluded(self):
        true = np.array([[0, 1, 255]])
        pred = np.array([[0, 2, 1]])

        result = SegmentationMetrics.calculate(
            true,
            pred,
            ignore_index=255,
        )

        self.assertAlmostEqual(result["micro_iou"], 1 / 3)
        self.assertEqual(result["valid_pixels"], 2)
        self.assertEqual(result["ignored_pixels"], 1)

    def test_ignored_pixel_count(self):
        true = np.array([[255, 0], [1, 255]])
        pred = np.array([[1, 0], [1, 0]])

        result = SegmentationMetrics.calculate(
            true,
            pred,
            ignore_index=255,
        )

        self.assertEqual(result["ignored_pixels"], 2)

    def test_all_pixels_ignored_raises(self):
        mask = np.full((2, 2), 255, dtype=int)

        with self.assertRaises(ValueError):
            SegmentationMetrics.calculate(
                mask,
                mask,
                ignore_index=255,
            )

    def test_shape_mismatch_raises(self):
        true = np.zeros((2, 2), dtype=int)
        pred = np.zeros((2, 3), dtype=int)

        with self.assertRaises(ValueError):
            SegmentationMetrics.calculate(true, pred)

    def test_invalid_dimensions_raise(self):
        true = np.array([0, 1])
        pred = np.array([0, 1])

        with self.assertRaises(ValueError):
            SegmentationMetrics.calculate(true, pred)

    def test_empty_masks_raise(self):
        true = np.empty((0, 2), dtype=int)
        pred = np.empty((0, 2), dtype=int)

        with self.assertRaises(ValueError):
            SegmentationMetrics.calculate(true, pred)

    def test_non_integer_masks_raise(self):
        true = np.array([[0.0, 1.0]])
        pred = np.array([[0.0, 1.0]])

        with self.assertRaises(ValueError):
            SegmentationMetrics.calculate(true, pred)

    def test_segmentation_registry_integration(self):
        registry = EvaluatorRegistry()

        evaluator = registry.get("segmentation")

        self.assertEqual(evaluator.task_type, "segmentation")
        self.assertEqual(evaluator.modality, "image")
        self.assertIn("micro_iou", evaluator.supported_metrics)
        self.assertIs(
            evaluator.implementation,
            SegmentationMetrics,
        )

    def test_micro_iou_lookup(self):
        registry = EvaluatorRegistry()

        evaluators = registry.find_by_metric(
            "micro_iou",
            task_type="segmentation",
        )

        self.assertEqual(len(evaluators), 1)
        self.assertEqual(evaluators[0].name, "segmentation")


if __name__ == "__main__":
    unittest.main()