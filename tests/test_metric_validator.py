import unittest

from src.technical_evaluation.metrics.metric_detector import MetricDetector
from src.technical_evaluation.metrics.metric_validator import (
    MetricCompatibilityValidator,
)


class TestMetricCompatibilityValidator(unittest.TestCase):

    def setUp(self):
        self.detector = MetricDetector()
        self.validator = MetricCompatibilityValidator()

    def test_valid_metric_compatibility(self):
        detection = self.detector.detect(
            "NormalizedRecall@5%", "classification"
        )
        result = self.validator.validate(
            detection, "classification", "probability"
        )
        self.assertEqual(result.status, "PASS")

    def test_prediction_type_mismatch(self):
        detection = self.detector.detect(
            "NormalizedRecall@5%", "classification"
        )
        result = self.validator.validate(
            detection, "classification", "class_label"
        )
        self.assertEqual(result.status, "FAIL")

    def test_task_type_mismatch(self):
        detection = self.detector.detect("MAE", "regression")
        result = self.validator.validate(
            detection, "classification", "continuous"
        )
        self.assertEqual(result.status, "FAIL")

    def test_implemented_macro_f1_passes_legacy_compatibility(self):
        detection = self.detector.detect("Macro F1", "classification")
        result = self.validator.validate(
            detection, "classification", "class_label"
        )
        self.assertEqual(result.status, "PASS")
        self.assertEqual(result.metric_name, "macro_f1")
        self.assertEqual(result.expected_prediction_type, "class_label")
        self.assertEqual(result.evaluator_name, "multiclass_classification")
        self.assertEqual(
            result.expected_evaluator_input_contract,
            "multiclass_probability_matrix",
        )
        self.assertEqual(result.issues, [])

    def test_unknown_metric_failure(self):
        detection = self.detector.detect(
            "Unknown Metric", "classification"
        )
        result = self.validator.validate(
            detection, "classification", "probability"
        )
        self.assertEqual(result.status, "FAIL")

    def test_correct_evaluator_input_contract_passes(self):
        detection = self.detector.detect(
            "Macro F1",
            "classification",
            task_variant="multiclass",
        )
        result = self.validator.validate(
            detection,
            "classification",
            task_variant="multiclass",
            evaluator_input_contract="multiclass_probability_matrix",
        )
        self.assertEqual(result.status, "PASS")
        self.assertEqual(
            result.expected_evaluator_input_contract,
            "multiclass_probability_matrix",
        )
        self.assertEqual(
            result.actual_evaluator_input_contract,
            "multiclass_probability_matrix",
        )

    def test_wrong_evaluator_input_contract_fails(self):
        detection = self.detector.detect(
            "Macro F1",
            "classification",
            task_variant="multiclass",
        )
        result = self.validator.validate(
            detection,
            "classification",
            task_variant="multiclass",
            evaluator_input_contract="binary_probability_vector",
        )
        self.assertEqual(result.status, "FAIL")
        self.assertTrue(
            any("Evaluator input contract mismatch" in issue
                for issue in result.issues)
        )

    def test_task_variant_mismatch_fails(self):
        detection = self.detector.detect(
            "Macro F1",
            "classification",
            task_variant="multiclass",
        )
        result = self.validator.validate(
            detection,
            "classification",
            task_variant="binary",
        )
        self.assertEqual(result.status, "FAIL")

    def test_ambiguous_metric_produces_warning(self):
        detection = self.detector.detect(
            "log_loss",
            "classification",
        )
        result = self.validator.validate(
            detection,
            "classification",
        )
        self.assertEqual(result.status, "WARNING")
        self.assertTrue(
            any("Multiple evaluators" in issue for issue in result.issues)
        )

    def test_wrong_segmentation_evaluator_contract_fails(self):
        detection = self.detector.detect(
            "Micro IoU",
            "segmentation",
        )
        result = self.validator.validate(
            detection,
            "segmentation",
            evaluator_input_contract="segmentation_mask",
        )
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(
            result.expected_evaluator_input_contract,
            "segmentation_label_mask",
        )
        self.assertEqual(
            result.actual_evaluator_input_contract,
            "segmentation_mask",
        )
        self.assertTrue(
            any(
                "Evaluator input contract mismatch" in issue
                for issue in result.issues
            )
        )

    def test_correct_segmentation_evaluator_contract_passes(self):
        detection = self.detector.detect(
            "Micro IoU",
            "segmentation",
        )
        result = self.validator.validate(
            detection,
            "segmentation",
            evaluator_input_contract="segmentation_label_mask",
        )
        self.assertEqual(result.status, "PASS")
        self.assertEqual(
            result.expected_evaluator_input_contract,
            "segmentation_label_mask",
        )
        self.assertEqual(
            result.actual_evaluator_input_contract,
            "segmentation_label_mask",
        )
        self.assertEqual(result.issues, [])


if __name__ == "__main__":
    unittest.main()
