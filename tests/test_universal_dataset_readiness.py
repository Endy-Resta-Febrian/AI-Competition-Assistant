import unittest

import pandas as pd

from src.dataset.readiness_gate import UniversalDatasetReadinessGate


class TestUniversalDatasetReadinessGate(unittest.TestCase):

    def setUp(self):
        self.gate = UniversalDatasetReadinessGate()

    def make_regression_data(self):
        n = 30
        return pd.DataFrame({
            "age": [20 + (i % 10) for i in range(n)],
            "city": ["north", "south", "east"] * 10,
            "target": [100.0 + (i * 10.0) for i in range(n)],
        })

    def make_binary_data(self):
        n = 30
        return pd.DataFrame({
            "age": [20 + (i % 10) for i in range(n)],
            "city": ["north", "south", "east"] * 10,
            "target": ["yes", "no"] * 15,
        })

    def make_multiclass_data(self):
        n = 30
        return pd.DataFrame({
            "age": [20 + (i % 10) for i in range(n)],
            "city": ["north", "south", "east"] * 10,
            "target": ["low", "medium", "high"] * 10,
        })

    def test_regression_dataset_ready(self):
        result = self.gate.evaluate(
            self.make_regression_data(),
            target_column="target",
            task_type="regression",
        )
        self.assertEqual(result.status, "READY")
        self.assertTrue(result.ready)

    def test_binary_classification_dataset_ready(self):
        result = self.gate.evaluate(
            self.make_binary_data(),
            target_column="target",
            task_type="classification",
        )
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.task_variant, "binary")

    def test_multiclass_dataset_ready(self):
        result = self.gate.evaluate(
            self.make_multiclass_data(),
            target_column="target",
            task_type="classification",
        )
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.task_variant, "multiclass")

    def test_unknown_selected_feature_blocks_dataset(self):
        df = self.make_regression_data()
        df["opaque_code"] = range(30)

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["feature_schema"]["status"],
            "BLOCKED",
        )
    def test_explicit_role_resolves_unknown_feature(self):
        df = self.make_regression_data()
        df["opaque_code"] = range(30)

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
            declared_roles={"opaque_code": "numerical"},
        )

        self.assertEqual(result.status, "READY")
        self.assertIn(
            "opaque_code",
            result.feature_roles["numerical"],
        )
    def test_numeric_target_without_task_is_blocked(self):
        result = self.gate.evaluate(
            self.make_regression_data(),
            target_column="target",
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["target_task"]["status"],
            "BLOCKED",
        )

    def test_feature_missing_values_use_imputation_policy(self):
        df = self.make_regression_data()
        df.loc[0, "age"] = None

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        self.assertEqual(
            result.checks["missing_values"]["status"],
            "PASS",
        )
        self.assertEqual(result.status, "READY")

    def test_duplicate_rows_block_without_review(self):
        df = self.make_regression_data()
        df.loc[1] = df.loc[0]

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["duplicate_rows"]["status"],
            "BLOCKED",
        )

    def test_duplicate_rows_require_recorded_review(self):
        df = self.make_regression_data()
        df.loc[1] = df.loc[0]

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
            reviewed_findings={
                "duplicate_rows": (
                    "Repeated observations were checked and confirmed valid."
                )
            },
        )

        self.assertEqual(
            result.checks["duplicate_rows"]["status"],
            "REVIEWED",
        )
        self.assertEqual(result.status, "READY")
        self.assertTrue(result.ready)

        details = result.checks["duplicate_rows"]["details"]
        self.assertGreater(details["count"], 0)
        self.assertEqual(
            details["review_rationale"],
            "Repeated observations were checked and confirmed valid.",
        )

    def test_outliers_block_without_review(self):
        df = self.make_regression_data()
        df.loc[0, "age"] = 10000

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["outliers"]["status"],
            "BLOCKED",
        )

    def test_leakage_suspicion_blocks_without_review(self):
        df = self.make_regression_data()
        df["future_result"] = ["A", "B", "C"] * 10

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
            declared_roles={"future_result": "categorical"},
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["potential_leakage"]["status"],
            "BLOCKED",
        )

    def test_class_with_too_few_samples_is_blocked(self):
        df = self.make_binary_data()
        df["target"] = ["yes"] * 28 + ["no"] * 2

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="classification",
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["sample_size"]["status"],
            "BLOCKED",
        )

    def test_id_must_be_unique_and_non_null(self):
        df = self.make_regression_data()
        df.insert(0, "record_id", range(30))
        df.loc[1, "record_id"] = 0

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
            id_column="record_id",
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["id_integrity"]["status"],
            "BLOCKED",
        )

    def test_test_dataset_must_contain_selected_features(self):
        train = self.make_regression_data()
        test = pd.DataFrame({
            "age": [21, 22, 23],
        })

        result = self.gate.evaluate(
            train,
            target_column="target",
            task_type="regression",
            test_dataframe=test,
        )

        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(
            result.checks["test_schema"]["status"],
            "BLOCKED",
        )

    def test_gate_does_not_modify_source_dataframe(self):
        df = self.make_regression_data()
        before = df.copy(deep=True)

        self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        pd.testing.assert_frame_equal(df, before)


    def test_high_cardinality_quantitative_feature_is_ready_without_declaration(self):
        df = self.make_regression_data()
        df["claim_amount"] = range(30)

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        self.assertEqual(result.status, "READY")
        self.assertEqual(
            result.checks["feature_schema"]["status"],
            "PASS",
        )
        self.assertIn(
            "claim_amount",
            result.feature_roles["numerical"],
        )


    def test_target_outliers_do_not_block_feature_readiness(self):
        df = self.make_regression_data()
        df["target"] = [float(i) for i in range(29)] + [10000.0]

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
        )

        self.assertEqual(
            result.checks["outliers"]["status"],
            "PASS",
        )
        self.assertEqual(result.status, "READY")


    def test_outliers_can_be_reviewed(self):
        df = self.make_regression_data()
        df.loc[0, "age"] = 10000

        rationale = "Extreme age value was investigated and confirmed valid."

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
            reviewed_findings={"outliers": rationale},
        )

        check = result.checks["outliers"]
        self.assertEqual(check["status"], "REVIEWED")
        self.assertEqual(
            check["details"]["review_rationale"],
            rationale,
        )
        self.assertGreater(
            check["details"]["findings"]["age"]["outlier_count"],
            0,
        )
        self.assertEqual(result.status, "READY")
        self.assertTrue(result.ready)

    def test_potential_leakage_can_be_reviewed(self):
        df = self.make_regression_data()
        df["future_result"] = ["A", "B", "C"] * 10

        rationale = (
            "Feature was investigated and confirmed available "
            "before prediction time."
        )

        result = self.gate.evaluate(
            df,
            target_column="target",
            task_type="regression",
            declared_roles={"future_result": "categorical"},
            reviewed_findings={"potential_leakage": rationale},
        )

        check = result.checks["potential_leakage"]
        self.assertEqual(check["status"], "REVIEWED")
        self.assertEqual(
            check["details"]["review_rationale"],
            rationale,
        )
        self.assertTrue(check["details"]["findings"])
        self.assertEqual(result.status, "READY")
        self.assertTrue(result.ready)

if __name__ == "__main__":
    unittest.main()
