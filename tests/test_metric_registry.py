import unittest

from src.evaluation.metric_registry import (
    EvaluationMetricRegistry,
    MetricDefinition,
)


class TestEvaluationMetricRegistry(unittest.TestCase):

    def setUp(self):
        self.registry = EvaluationMetricRegistry()

    def test_default_registry_contains_supported_metrics(self):
        classification = self.registry.list_metrics("classification")
        regression = self.registry.list_metrics("regression")

        self.assertEqual(len(classification), 13)
        self.assertEqual(len(regression), 6)
        segmentation = self.registry.list_metrics("segmentation")
        self.assertEqual(len(segmentation), 1)

        detection = self.registry.list_metrics("detection")
        self.assertEqual(len(detection), 5)


    def test_resolves_canonical_metric_names(self):
        self.assertEqual(
            self.registry.resolve("NORMALIZED_RECALL_AT_K"),
            "normalized_recall_at_k",
        )

    def test_resolves_metric_aliases(self):
        self.assertEqual(
            self.registry.resolve("NormalizedRecall@5%"),
            "normalized_recall_at_k",
        )
        self.assertEqual(
            self.registry.resolve("pr_auc"),
            "average_precision",
        )
        self.assertEqual(
            self.registry.resolve("adjusted r2"),
            "adjusted_r2",
        )

    def test_classification_metric_metadata(self):
        metric = self.registry.get("NormalizedRecall@5%")

        self.assertEqual(metric.task_type, "classification")
        self.assertEqual(metric.direction, "maximize")
        self.assertEqual(metric.prediction_type, "probability")
        self.assertEqual(
            metric.parameters,
            frozenset({"audit_fraction", "positive_label"}),
        )

    def test_regression_metric_metadata(self):
        metric = self.registry.get("adjusted_r2")

        self.assertEqual(metric.task_type, "regression")
        self.assertEqual(metric.direction, "maximize")
        self.assertEqual(metric.prediction_type, "prediction")
        self.assertEqual(metric.parameters, frozenset({"feature_count"}))

    def test_list_metrics_filters_by_task_type(self):
        classification = self.registry.list_metrics("classification")
        regression = self.registry.list_metrics("regression")

        self.assertTrue(
            all(item.task_type == "classification" for item in classification)
        )
        self.assertTrue(
            all(item.task_type == "regression" for item in regression)
        )

    def test_validate_rejects_wrong_task_type(self):
        with self.assertRaises(ValueError):
            self.registry.validate("mae", task_type="classification")

    def test_unknown_metric_is_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.get("unsupported_metric")

    def test_duplicate_metric_registration_is_rejected(self):
        definition = MetricDefinition(
            name="mae",
            task_type="regression",
            direction="minimize",
            prediction_type="prediction",
        )

        with self.assertRaises(ValueError):
            self.registry.register(definition)

    def test_duplicate_alias_registration_is_rejected(self):
        definition = MetricDefinition(
            name="custom_metric",
            task_type="regression",
            direction="minimize",
            prediction_type="prediction",
            aliases=("pr_auc",),
        )

        with self.assertRaises(ValueError):
            self.registry.register(definition)

    def test_custom_metric_registration(self):
        definition = MetricDefinition(
            name="custom_score",
            task_type="classification",
            direction="maximize",
            prediction_type="probability",
            aliases=("my_score",),
            parameters=frozenset({"threshold"}),
        )

        self.registry.register(definition)

        self.assertEqual(
            self.registry.resolve("my_score"),
            "custom_score",
        )
        self.assertEqual(
            self.registry.get("custom_score").parameters,
            frozenset({"threshold"}),
        )

    def test_invalid_metric_definition_is_rejected(self):
        with self.assertRaises(ValueError):
            MetricDefinition(
                name="",
                task_type="classification",
                direction="maximize",
                prediction_type="probability",
            )

        with self.assertRaises(ValueError):
            MetricDefinition(
                name="invalid_task",
                task_type="multiclass",
                direction="maximize",
                prediction_type="probability",
            )

        with self.assertRaises(ValueError):
            MetricDefinition(
                name="invalid_direction",
                task_type="classification",
                direction="unknown",
                prediction_type="probability",
            )

        with self.assertRaises(ValueError):
            MetricDefinition(
                name="invalid_alias",
                task_type="classification",
                direction="maximize",
                prediction_type="probability",
                aliases=("",),
            )

    def test_additional_competition_metric_metadata(self):
        macro_f1 = self.registry.get("Macro F1 Score")
        self.assertEqual(macro_f1.task_type, "classification")
        self.assertEqual(macro_f1.direction, "maximize")
        self.assertEqual(macro_f1.prediction_type, "class_label")

        ks = self.registry.get("Kolmogorov-Smirnov")
        self.assertEqual(ks.task_type, "classification")
        self.assertEqual(ks.direction, "maximize")
        self.assertEqual(ks.prediction_type, "probability")

        iou = self.registry.get("Intersection over Union")
        self.assertEqual(iou.task_type, "segmentation")
        self.assertEqual(iou.direction, "maximize")
        self.assertEqual(iou.prediction_type, "mask")

    def test_segmentation_task_filter(self):
        metrics = self.registry.list_metrics("segmentation")
        self.assertEqual([item.name for item in metrics], ["micro_iou"])

    def test_invalid_task_filter_is_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.list_metrics("unknown_task")


    def test_multiclass_metrics_are_registered(self):
        expected = {
            "accuracy",
            "micro_f1",
            "weighted_f1",
        }

        classification = {
            item.name
            for item in self.registry.list_metrics("classification")
        }

        self.assertTrue(expected.issubset(classification))

        for name in expected:
            metric = self.registry.get(name)
            self.assertEqual(metric.task_type, "classification")
            self.assertEqual(metric.direction, "maximize")
            self.assertEqual(metric.prediction_type, "class_label")


if __name__ == "__main__":
    unittest.main()
