import unittest

import pandas as pd

from src.technical_evaluation.engine import TechnicalEvaluationEngine


class TestTechnicalEvaluationEngine(unittest.TestCase):

    def setUp(self):
        self.engine = TechnicalEvaluationEngine()

        self.train = pd.DataFrame({
            "claim_id": [1, 2, 3, 4],
            "age": [20, 30, 40, 50],
            "income": [100, 200, 300, 400],
            "label": [0, 1, 0, 1],
        })

        self.test = pd.DataFrame({
            "claim_id": [5, 6],
            "age": [25, 35],
            "income": [150, 250],
        })

        self.sample = pd.DataFrame({
            "claim_id": [5, 6],
            "fraud_probability": [0.0, 0.0],
        })

        self.submission = pd.DataFrame({
            "claim_id": [5, 6],
            "fraud_probability": [0.2, 0.8],
        })

        self.base_config = {
            "competition_name": "Synthetic Competition",
            "train_df": self.train,
            "test_df": self.test,
            "feature_columns": ["age", "income"],
            "id_column": "claim_id",
            "target_column": "label",
            "task_type": "classification",
            "metric_name": "NormalizedRecall@5%",
            "prediction_type": "probability",
            "numerical_columns": ["age", "income"],
            "constraints": {},
            "submission": self.submission,
            "sample_submission": self.sample,
            "prediction_columns": ["fraud_probability"],
            "prediction_bounds": {
                "fraud_probability": (0.0, 1.0)
            },
        }

    def evaluate(self, **overrides):
        config = self.base_config.copy()
        config.update(overrides)
        return self.engine.evaluate(**config)

    def test_full_valid_evaluation(self):
        result = self.evaluate()
        self.assertEqual(result.overall_status, "PASS")

    def test_schema_profile_respects_declared_roles_and_keeps_unknown_informational(self):
        train = self.train.copy()
        train["severity_code"] = [1, 2, 1, 2]
        train["review"] = [
            "Needs review",
            "Check later",
            "Looks fine",
            "Needs review",
        ]

        test = self.test.copy()
        test["severity_code"] = [1, 2]
        test["review"] = ["Check later", "Looks fine"]

        result = self.evaluate(
            train_df=train,
            test_df=test,
            feature_columns=["age", "income", "severity_code"],
            numerical_columns=["age", "income"],
            categorical_columns=["severity_code"],
            ordinal_columns=[],
        )

        schema = result.checks["schema_profiling"]
        columns = {
            item["column"]: item
            for item in schema["columns"]
        }

        self.assertEqual(schema["status"], "PASS")
        self.assertEqual(
            columns["severity_code"]["semantic_role"],
            "categorical",
        )
        self.assertEqual(columns["review"]["semantic_role"], "unknown")
        self.assertIn("review", schema["unknown_columns"])

        # Unknown inference is informational, not an automatic failure.
        self.assertEqual(result.overall_status, "PASS")

    def test_unknown_selected_feature_is_non_blocking_warning(self):
        train = pd.DataFrame({
            "record_id": range(1, 31),
            "opaque_code": range(30),
            "target": [float(i) + 0.25 for i in range(30)],
        })

        result = self.evaluate(
            train_df=train,
            test_df=None,
            feature_columns=["opaque_code"],
            id_column="record_id",
            target_column="target",
            task_type="regression",
            metric_name=None,
            prediction_type=None,
            numerical_columns=[],
            categorical_columns=[],
            ordinal_columns=[],
            submission=None,
            sample_submission=None,
            constraints=None,
        )

        feature_check = result.checks["feature_validation"]
        schema_check = result.checks["schema_profiling"]

        self.assertEqual(feature_check["status"], "WARNING")
        self.assertEqual(
            feature_check["checks"]["features_without_roles"],
            [],
        )
        self.assertEqual(
            feature_check["checks"]["unresolved_features"],
            ["opaque_code"],
        )
        self.assertEqual(schema_check["status"], "WARNING")
        self.assertEqual(
            schema_check["unresolved_feature_columns"],
            ["opaque_code"],
        )
        self.assertNotEqual(result.overall_status, "FAIL")
    def test_target_leakage_fails(self):
        result = self.evaluate(
            feature_columns=["age", "income", "label"],
            numerical_columns=["age", "income", "label"],
        )
        self.assertEqual(result.overall_status, "FAIL")

    def test_metric_prediction_mismatch_fails(self):
        result = self.evaluate(prediction_type="class_label")
        self.assertEqual(result.overall_status, "FAIL")

    def test_missing_submission_is_not_checked(self):
        result = self.evaluate(
            submission=None,
            sample_submission=None,
        )
        self.assertEqual(result.overall_status, "NOT_CHECKED")
        self.assertEqual(
            result.checks["submission_validation"]["status"],
            "NOT_CHECKED",
        )

    def test_constraint_violation_fails(self):
        result = self.evaluate(
            constraints={"max_audit_fraction": 0.05},
            evidence={"audit_fraction": 0.10},
        )
        self.assertEqual(result.overall_status, "FAIL")

    def test_unknown_metric_fails(self):
        result = self.evaluate(metric_name="Unknown Metric")
        self.assertEqual(result.overall_status, "FAIL")

    def test_report_contains_all_checks(self):
        result = self.evaluate()

        expected = {
            "dataset_integrity",
            "feature_validation",
            "schema_profiling",
            "leakage_detection",
            "metric_detection",
            "metric_compatibility",
            "constraint_validation",
            "submission_validation",
        }

        self.assertEqual(set(result.checks.keys()), expected)

    def test_report_summary(self):
        result = self.evaluate()
        summary = result.summary()

        self.assertEqual(
            summary["competition_name"],
            "Synthetic Competition",
        )
        self.assertEqual(summary["total_checks"], 8)
        self.assertEqual(summary["overall_status"], "PASS")


    def test_multiclass_variant_reaches_metric_detector(self):
        result = self.evaluate(
            metric_name="macro_f1",
            task_variant="multiclass",
            prediction_type=None,
            evaluator_input_contract="multiclass_probability_matrix",
        )

        detection = result.checks["metric_detection"]
        compatibility = result.checks["metric_compatibility"]

        self.assertEqual(detection["status"], "PASS")
        self.assertEqual(detection["task_variant"], "multiclass")
        self.assertEqual(
            detection["evaluator_name"],
            "multiclass_classification",
        )
        self.assertEqual(compatibility["status"], "PASS")

    def test_wrong_evaluator_contract_fails_compatibility(self):
        result = self.evaluate(
            metric_name="macro_f1",
            task_variant="multiclass",
            prediction_type=None,
            evaluator_input_contract="binary_probability_vector",
        )

        compatibility = result.checks["metric_compatibility"]
        self.assertEqual(compatibility["status"], "FAIL")

    def test_missing_compatibility_metadata_remains_not_checked(self):
        result = self.evaluate(
            prediction_type=None,
            task_variant=None,
            evaluator_input_contract=None,
        )

        self.assertEqual(
            result.checks["metric_compatibility"]["status"],
            "NOT_CHECKED",
        )


if __name__ == "__main__":
    unittest.main()
