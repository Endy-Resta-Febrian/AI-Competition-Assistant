import unittest

from src.technical_evaluation.metrics.metric_detector import MetricDetector


class TestMetricDetector(unittest.TestCase):

    def setUp(self):
        self.detector = MetricDetector()

    def test_supported_metric(self):
        result = self.detector.detect(
            "NormalizedRecall@5%", "classification"
        )
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.task_variant, "binary")
        self.assertEqual(result.evaluator_name, "binary_classification")
        self.assertEqual(
            result.evaluator_input_contract,
            "binary_probability_vector",
        )

    def test_registered_and_implemented_macro_f1(self):
        result = self.detector.detect("Macro F1", "classification")
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.resolved_metric, "macro_f1")
        self.assertEqual(result.task_variant, "multiclass")
        self.assertEqual(
            result.evaluator_name,
            "multiclass_classification",
        )
        self.assertEqual(
            result.evaluator_input_contract,
            "multiclass_probability_matrix",
        )

    def test_segmentation_metric_is_supported(self):
        result = self.detector.detect("Micro IoU", "segmentation")
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.resolved_metric, "micro_iou")
        self.assertEqual(result.evaluator_name, "segmentation")
        self.assertEqual(
            result.evaluator_input_contract,
            "segmentation_label_mask",
        )

    def test_ks_statistic_without_evaluator(self):
        result = self.detector.detect("Kolmogorov-Smirnov", "classification")
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertIsNone(result.evaluator_name)

    def test_unknown_metric(self):
        result = self.detector.detect("Unknown Metric", "classification")
        self.assertEqual(result.status, "UNSUPPORTED")

    def test_task_mismatch(self):
        result = self.detector.detect("MAE", "classification")
        self.assertEqual(result.status, "NEEDS_REVIEW")

    def test_empty_metric_name(self):
        result = self.detector.detect("", "classification")
        self.assertEqual(result.status, "NEEDS_REVIEW")

    def test_metric_alias(self):
        result = self.detector.detect("pr_auc", "classification")
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.resolved_metric, "average_precision")

    def test_log_loss_without_variant_is_ambiguous(self):
        result = self.detector.detect("log_loss", "classification")
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertIsNone(result.evaluator_name)
        self.assertIn("Multiple evaluators", result.message)

    def test_log_loss_with_binary_variant(self):
        result = self.detector.detect(
            "log_loss",
            "classification",
            task_variant="binary",
        )
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.evaluator_name, "binary_classification")

    def test_log_loss_with_multiclass_variant(self):
        result = self.detector.detect(
            "log_loss",
            "classification",
            task_variant="multiclass",
        )
        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(
            result.evaluator_name,
            "multiclass_classification",
        )

    def test_unknown_task_variant_does_not_select_evaluator(self):
        result = self.detector.detect(
            "log_loss",
            "classification",
            task_variant="unknown",
        )
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertIsNone(result.evaluator_name)


    def test_multiclass_metrics_are_supported(self):
        for metric_name in ("accuracy", "micro_f1", "weighted_f1"):
            with self.subTest(metric=metric_name):
                result = self.detector.detect(
                    metric_name,
                    "classification",
                    task_variant="multiclass",
                )

                self.assertEqual(result.status, "SUPPORTED")
                self.assertEqual(
                    result.task_variant,
                    "multiclass",
                )
                self.assertEqual(
                    result.evaluator_name,
                    "multiclass_classification",
                )
                self.assertEqual(
                    result.evaluator_input_contract,
                    "multiclass_probability_matrix",
                )


if __name__ == "__main__":
    unittest.main()
