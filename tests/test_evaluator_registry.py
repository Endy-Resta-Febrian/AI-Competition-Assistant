import unittest

from src.evaluation.evaluator_registry import (
    EvaluatorDefinition,
    EvaluatorRegistry,
)
from src.evaluation.classification_metrics import ClassificationMetrics
from src.evaluation.multiclass_metrics import MulticlassMetrics
from src.evaluation.regression_metrics import RegressionMetrics
from src.evaluation.detection_metrics import DetectionMetrics


class TestEvaluatorRegistry(unittest.TestCase):

    def setUp(self):
        self.registry = EvaluatorRegistry()

    def test_default_evaluators_are_registered(self):
        self.assertEqual(len(self.registry.list_evaluators()), 5)

    def test_binary_evaluator_metadata(self):
        evaluator = self.registry.get("binary_classification")

        self.assertEqual(evaluator.task_type, "classification")
        self.assertEqual(evaluator.task_variant, "binary")
        self.assertEqual(
            evaluator.input_contract,
            "binary_probability_vector",
        )
        self.assertIs(evaluator.implementation, ClassificationMetrics)

    def test_multiclass_evaluator_metadata(self):
        evaluator = self.registry.get("multiclass_classification")

        self.assertEqual(evaluator.task_type, "classification")
        self.assertEqual(evaluator.task_variant, "multiclass")
        self.assertEqual(
            evaluator.input_contract,
            "multiclass_probability_matrix",
        )
        self.assertIn("macro_f1", evaluator.supported_metrics)
        self.assertIs(evaluator.implementation, MulticlassMetrics)

    def test_regression_evaluator_metadata(self):
        evaluator = self.registry.get("regression")

        self.assertEqual(evaluator.task_type, "regression")
        self.assertIsNone(evaluator.task_variant)
        self.assertEqual(
            evaluator.input_contract,
            "regression_prediction_vector",
        )
        self.assertIs(evaluator.implementation, RegressionMetrics)

    def test_log_loss_has_multiple_evaluators(self):
        evaluators = self.registry.find_by_metric("log_loss")
        self.assertEqual(len(evaluators), 2)

    def test_log_loss_can_be_filtered_by_task_family(self):
        evaluators = self.registry.find_by_metric(
            "log_loss",
            task_type="classification",
        )
        self.assertEqual(len(evaluators), 2)

    def test_log_loss_can_be_filtered_by_variant(self):
        evaluators = self.registry.find_by_metric(
            "log_loss",
            task_type="classification",
            task_variant="multiclass",
        )

        self.assertEqual(len(evaluators), 1)
        self.assertEqual(
            evaluators[0].name,
            "multiclass_classification",
        )

    def test_binary_metric_lookup(self):
        evaluators = self.registry.find_by_metric(
            "roc_auc",
            task_type="classification",
            task_variant="binary",
        )

        self.assertEqual(len(evaluators), 1)
        self.assertEqual(
            evaluators[0].name,
            "binary_classification",
        )

    def test_list_evaluators_can_filter_task_variant(self):
        evaluators = self.registry.list_evaluators(
            task_type="classification",
            task_variant="binary",
        )

        self.assertEqual(len(evaluators), 1)
        self.assertEqual(evaluators[0].name, "binary_classification")

    def test_registered_metric_support(self):
        self.assertTrue(
            self.registry.supports_metric(
                "macro_f1",
                task_type="classification",
                task_variant="multiclass",
            )
        )

        self.assertTrue(
            self.registry.supports_metric(
                "micro_iou",
                task_type="segmentation",
            )
        )

    def test_detection_evaluator_metadata(self):
        evaluator = self.registry.get("object_detection")

        self.assertEqual(evaluator.task_type, "detection")
        self.assertIsNone(evaluator.task_variant)
        self.assertEqual(
            evaluator.input_contract,
            "detection_boxes_scores_labels",
        )
        self.assertIn(
            "mean_average_precision_at_iou",
            evaluator.supported_metrics,
        )
        self.assertIs(evaluator.implementation, DetectionMetrics)

    def test_detection_metric_lookup(self):
        evaluators = self.registry.find_by_metric(
            "mean_average_precision_at_iou",
            task_type="detection",
        )
        self.assertEqual(len(evaluators), 1)
        self.assertEqual(evaluators[0].name, "object_detection")

    def test_duplicate_evaluator_is_rejected(self):
        definition = EvaluatorDefinition(
            name="regression",
            task_type="regression",
            input_contract="regression_prediction_vector",
            supported_metrics=frozenset({"mae"}),
            implementation=RegressionMetrics,
        )

        with self.assertRaises(ValueError):
            self.registry.register(definition)

    def test_invalid_implementation_is_rejected(self):
        class InvalidEvaluator:
            pass

        with self.assertRaises(ValueError):
            EvaluatorDefinition(
                name="invalid",
                task_type="custom",
                input_contract="custom_input",
                supported_metrics=frozenset({"custom_metric"}),
                implementation=InvalidEvaluator,
            )

    def test_unknown_evaluator_is_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.get("unknown_evaluator")

    def test_empty_task_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            EvaluatorDefinition(
                name="invalid",
                task_type="classification",
                task_variant=" ",
                input_contract="custom_input",
                supported_metrics=frozenset({"custom_metric"}),
                implementation=ClassificationMetrics,
            )


if __name__ == "__main__":
    unittest.main()
