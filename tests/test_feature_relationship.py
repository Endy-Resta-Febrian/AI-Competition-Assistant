import json
import unittest

import numpy as np
import pandas as pd

from src.features.relationship import FeatureTargetRelationshipAnalyzer


class TestFeatureTargetRelationshipAnalyzer(unittest.TestCase):

    @staticmethod
    def regression_data():
        x = np.arange(1, 61, dtype=float)
        return pd.DataFrame({
            "amount": x,
            "target": 2.5 * x + np.sin(x),
        })

    @staticmethod
    def classification_data():
        x = np.concatenate([
            np.linspace(-3, -1, 30),
            np.linspace(-0.5, 0.5, 30),
            np.linspace(1, 3, 30),
        ])
        y = np.repeat(["low", "middle", "high"], 30)
        return pd.DataFrame({"score": x, "target": y})

    def test_numeric_regression_uses_pearson_spearman_and_mi(self):
        result = FeatureTargetRelationshipAnalyzer(
            self.regression_data(), "target", "regression"
        ).analyze()

        feature = result["features"][0]
        self.assertEqual(feature["status"], "ANALYZED")
        self.assertIn("pearson", feature["methods"])
        self.assertIn("spearman", feature["methods"])
        self.assertIn("mutual_information", feature["methods"])

    def test_categorical_regression_uses_group_tests(self):
        category = np.repeat(["A", "B", "C"], 20)
        target = np.concatenate([
            np.linspace(0, 3, 20),
            np.linspace(5, 8, 20),
            np.linspace(10, 13, 20),
        ])
        df = pd.DataFrame({"city": category, "target": target})

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        methods = result["features"][0]["methods"]
        self.assertIn("anova", methods)
        self.assertIn("kruskal", methods)

    def test_numeric_multiclass_classification_uses_group_tests_and_mi(self):
        result = FeatureTargetRelationshipAnalyzer(
            self.classification_data(), "target", "classification"
        ).analyze()

        methods = result["features"][0]["methods"]
        self.assertIn("anova", methods)
        self.assertIn("kruskal", methods)
        self.assertIn("mutual_information", methods)

    def test_categorical_classification_uses_chi_square_and_cramers_v(self):
        category = np.repeat(["A", "B", "C"], 30)
        target = np.repeat(["one", "two", "three"], 30)
        df = pd.DataFrame({"category": category, "target": target})

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "classification",
        ).analyze()

        method = result["features"][0]["methods"]["chi_square"]
        self.assertIn("p_value", method)
        self.assertIn("effect_size", method)
        self.assertEqual(
            method["effect_size_name"],
            "bias_corrected_cramers_v",
        )

    def test_binary_classification_is_supported(self):
        x = np.arange(60, dtype=float)
        df = pd.DataFrame({
            "x": x,
            "target": np.where(x >= 30, "positive", "negative"),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "classification",
            declared_roles={"x": "numerical"},
        ).analyze()

        self.assertEqual(result["target_summary"]["class_count"], 2)
        self.assertIn(
            "mutual_information",
            result["features"][0]["methods"],
        )

    def test_multiclass_classification_is_supported(self):
        result = FeatureTargetRelationshipAnalyzer(
            self.classification_data(), "target", "classification"
        ).analyze()

        self.assertEqual(result["target_summary"]["class_count"], 3)

    def test_ordered_categorical_feature_is_analyzed(self):
        df = pd.DataFrame({
            "rating": pd.Categorical(
                ["low", "medium", "high"] * 20,
                categories=["low", "medium", "high"],
                ordered=True,
            ),
            "target": np.arange(60, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "ANALYZED")
        self.assertEqual(
            result["features"][0]["representation"],
            "declared_or_numeric_order",
        )

    def test_ordinal_order_can_be_supplied_explicitly(self):
        df = pd.DataFrame({
            "rating": ["low", "medium", "high"] * 20,
            "target": np.arange(60, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df,
            "target",
            "regression",
            declared_roles={"rating": "ordinal"},
            ordinal_orders={
                "rating": ["low", "medium", "high"]
            },
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "ANALYZED")

    def test_ordinal_without_order_is_skipped(self):
        df = pd.DataFrame({
            "rating": ["low", "medium", "high"] * 20,
            "target": np.arange(60, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df,
            "target",
            "regression",
            declared_roles={"rating": "ordinal"},
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "SKIPPED")
        self.assertEqual(
            result["features"][0]["skip_reason"],
            "ordinal_order_not_defined",
        )

    def test_datetime_regression_is_analyzed(self):
        dates = pd.date_range("2025-01-01", periods=40, freq="D")
        df = pd.DataFrame({
            "created_at": dates,
            "target": np.arange(40, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "ANALYZED")
        self.assertEqual(
            result["features"][0]["representation"],
            "elapsed_days_from_first_valid_timestamp",
        )

    def test_datetime_classification_is_analyzed(self):
        dates = pd.date_range("2025-01-01", periods=60, freq="D")
        df = pd.DataFrame({
            "created_at": dates,
            "target": np.repeat(["A", "B", "C"], 20),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "classification",
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "ANALYZED")

    def test_text_feature_is_skipped(self):
        df = pd.DataFrame({
            "description": [
                f"This is a sufficiently long description number {i}."
                for i in range(30)
            ],
            "target": np.arange(30, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "SKIPPED")

    def test_unknown_feature_is_skipped(self):
        df = pd.DataFrame({
            "opaque_code": [f"code_{i}" for i in range(30)],
            "target": np.arange(30, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(result["features"][0]["semantic_role"], "unknown")
        self.assertEqual(result["features"][0]["status"], "SKIPPED")

    def test_target_and_identifier_are_excluded(self):
        df = pd.DataFrame({
            "record_id": range(60),
            "amount": np.arange(60, dtype=float),
            "target": np.arange(60, dtype=float) * 2,
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(
            result["excluded_columns"]["identifier"],
            ["record_id"],
        )
        self.assertEqual(result["excluded_columns"]["target"], ["target"])
        self.assertEqual(
            [item["column"] for item in result["features"]],
            ["amount"],
        )

    def test_fdr_adjustment_is_reported(self):
        result = FeatureTargetRelationshipAnalyzer(
            self.regression_data(), "target", "regression"
        ).analyze()

        pearson = result["features"][0]["methods"]["pearson"]
        self.assertIn("p_value_adjusted", pearson)
        self.assertIn("significant_after_fdr", pearson)

    def test_missing_pairs_are_handled(self):
        df = self.regression_data()
        df.loc[0:4, "amount"] = np.nan

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(result["features"][0]["sample_size"], 55)

    def test_constant_feature_is_skipped(self):
        df = pd.DataFrame({
            "constant": [5.0] * 30,
            "target": np.arange(30, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "SKIPPED")

    def test_high_cardinality_categorical_feature_is_skipped(self):
        df = pd.DataFrame({
            "city": [f"city_{i}" for i in range(30)],
            "target": np.arange(30, dtype=float),
        })

        result = FeatureTargetRelationshipAnalyzer(
            df,
            "target",
            "regression",
            max_categories=5,
        ).analyze()

        self.assertEqual(result["features"][0]["status"], "SKIPPED")
        self.assertEqual(
            result["features"][0]["skip_reason"],
            "high_cardinality",
        )

    def test_precomputed_schema_profile_is_supported(self):
        from src.dataset.schema_profiler import UniversalSchemaProfiler

        df = self.regression_data()
        profile = UniversalSchemaProfiler(df).profile(
            target_column="target"
        )

        result = FeatureTargetRelationshipAnalyzer(
            df,
            "target",
            "regression",
            schema_profile=profile,
        ).analyze()

        self.assertEqual(result["summary"]["analyzed_features"], 1)

    def test_source_dataframe_is_not_modified(self):
        df = self.regression_data()
        original = df.copy(deep=True)

        FeatureTargetRelationshipAnalyzer(
            df, "target", "regression"
        ).analyze()

        pd.testing.assert_frame_equal(df, original)

    def test_result_is_json_serializable(self):
        result = FeatureTargetRelationshipAnalyzer(
            self.regression_data(), "target", "regression"
        ).analyze()

        encoded = json.dumps(result, allow_nan=False)
        self.assertIsInstance(encoded, str)

    def test_invalid_task_type_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureTargetRelationshipAnalyzer(
                self.regression_data(), "target", "clustering"
            )

    def test_non_numeric_regression_target_is_rejected(self):
        df = pd.DataFrame({
            "x": np.arange(10),
            "target": ["bad"] * 10,
        })

        with self.assertRaises(ValueError):
            FeatureTargetRelationshipAnalyzer(
                df, "target", "regression"
            ).analyze()

    def test_single_class_target_is_rejected(self):
        df = pd.DataFrame({
            "x": np.arange(10),
            "target": ["only_class"] * 10,
        })

        with self.assertRaises(ValueError):
            FeatureTargetRelationshipAnalyzer(
            df, "target", "classification",
        ).analyze()

    def test_rejects_invalid_alpha(self):
        with self.assertRaises(ValueError):
            FeatureTargetRelationshipAnalyzer(
                self.regression_data(),
                "target",
                "regression",
                alpha=1.5,
            )


if __name__ == "__main__":
    unittest.main()