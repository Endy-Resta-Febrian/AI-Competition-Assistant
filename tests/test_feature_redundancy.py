import json
import unittest

import numpy as np
import pandas as pd

from src.features.redundancy import FeatureRedundancyAnalyzer


class TestFeatureRedundancyAnalyzer(unittest.TestCase):

    @staticmethod
    def analyze(df, roles, **kwargs):
        return FeatureRedundancyAnalyzer(
            df,
            declared_roles=roles,
            **kwargs,
        ).analyze()

    @staticmethod
    def numeric_data():
        rng = np.random.default_rng(42)
        x = rng.normal(size=120)
        z = 0.95 * x + rng.normal(0, 0.05, size=120)
        return pd.DataFrame({"x": x, "z": z})

    def test_numeric_pair_uses_pearson_and_spearman(self):
        result = self.analyze(
            self.numeric_data(),
            {"x": "numerical", "z": "numerical"},
        )
        pair = result["pairs"][0]
        self.assertEqual(pair["status"], "ANALYZED")
        self.assertIn("pearson", pair["methods"])
        self.assertIn("spearman", pair["methods"])

    def test_high_positive_correlation_is_flagged(self):
        x = np.arange(50, dtype=float)
        df = pd.DataFrame({"x": x, "z": x * 2})
        result = self.analyze(df, {"x": "numerical", "z": "numerical"})
        self.assertTrue(result["pairs"][0]["high_association"])

    def test_high_negative_correlation_uses_absolute_value(self):
        x = np.arange(50, dtype=float)
        df = pd.DataFrame({"x": x, "z": -x})
        result = self.analyze(df, {"x": "numerical", "z": "numerical"})
        self.assertTrue(result["pairs"][0]["high_association"])
        self.assertLess(result["pairs"][0]["methods"]["pearson"]["statistic"], 0)

    def test_spearman_detects_monotonic_relationship(self):
        x = np.arange(1, 50, dtype=float)
        df = pd.DataFrame({"x": x, "z": x ** 2})
        result = self.analyze(df, {"x": "numerical", "z": "numerical"})
        self.assertAlmostEqual(
            result["pairs"][0]["methods"]["spearman"]["statistic"],
            1.0,
            places=8,
        )

    def test_categorical_pair_uses_cramers_v(self):
        category = np.repeat(["A", "B", "C"], 30)
        df = pd.DataFrame({"a": category, "b": category})
        result = self.analyze(df, {"a": "categorical", "b": "categorical"})
        pair = result["pairs"][0]
        self.assertIn("cramers_v", pair["methods"])
        self.assertAlmostEqual(
            pair["methods"]["cramers_v"]["effect_size"], 1.0, places=6
        )

    def test_numeric_categorical_pair_uses_correlation_ratio(self):
        category = np.repeat(["A", "B", "C"], 20)
        values = np.concatenate([
            np.linspace(0, 1, 20),
            np.linspace(10, 11, 20),
            np.linspace(20, 21, 20),
        ])
        df = pd.DataFrame({"amount": values, "group": category})
        result = self.analyze(
            df, {"amount": "numerical", "group": "categorical"}
        )
        self.assertIn("correlation_ratio", result["pairs"][0]["methods"])

    def test_ordered_categorical_uses_ordinal_rank(self):
        rating = pd.Categorical(
            ["low", "medium", "high"] * 20,
            categories=["low", "medium", "high"],
            ordered=True,
        )
        df = pd.DataFrame({"rating": rating, "amount": np.arange(60)})
        result = self.analyze(
            df, {"rating": "ordinal", "amount": "numerical"}
        )
        pair = result["pairs"][0]
        self.assertEqual(pair["status"], "ANALYZED")

    def test_explicit_ordinal_order_is_supported(self):
        df = pd.DataFrame({
            "rating": ["low", "medium", "high"] * 20,
            "amount": np.arange(60, dtype=float),
        })
        result = FeatureRedundancyAnalyzer(
            df,
            declared_roles={"rating": "ordinal", "amount": "numerical"},
            ordinal_orders={"rating": ["low", "medium", "high"]},
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_ordinal_without_order_is_treated_as_categorical(self):
        df = pd.DataFrame({
            "rating": ["low", "medium", "high"] * 20,
            "amount": np.arange(60, dtype=float),
        })
        result = self.analyze(
            df, {"rating": "ordinal", "amount": "numerical"}
        )
        pair = result["pairs"][0]
        self.assertIn("correlation_ratio", pair["methods"])
        self.assertIn("Ordinal order is not declared", pair["warnings"][0])

    def test_datetime_is_converted_to_elapsed_days(self):
        dates = pd.date_range("2025-01-01", periods=40, freq="D")
        df = pd.DataFrame({"created_at": dates, "amount": np.arange(40)})
        result = self.analyze(
            df, {"created_at": "datetime", "amount": "numerical"}
        )
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_text_feature_is_excluded_from_pair_analysis(self):
        df = pd.DataFrame({
            "description": ["long text " + str(i) for i in range(30)],
            "x": np.arange(30),
        })
        result = self.analyze(
            df, {"description": "text", "x": "numerical"}
        )
        self.assertEqual(result["summary"]["analyzed_pairs"], 0)
        self.assertEqual(
            result["excluded_columns"]["unsupported"][0]["column"],
            "description",
        )

    def test_unknown_feature_is_excluded(self):
        df = pd.DataFrame({
            "mystery": [f"code_{i}" for i in range(30)],
            "x": np.arange(30),
        })
        result = self.analyze(
            df, {"mystery": "unknown", "x": "numerical"}
        )
        self.assertEqual(result["summary"]["skipped_pairs"], 1)

    def test_identifier_is_excluded(self):
        df = pd.DataFrame({
            "record_id": range(40),
            "x": np.arange(40, dtype=float),
            "z": np.arange(40, dtype=float) * 2,
        })
        result = self.analyze(
            df,
            {
                "record_id": "identifier",
                "x": "numerical",
                "z": "numerical",
            },
        )
        self.assertEqual(result["excluded_columns"]["identifier"], ["record_id"])
        self.assertEqual(result["summary"]["total_pairs"], 1)

    def test_target_role_is_excluded(self):
        df = pd.DataFrame({
            "x": np.arange(40),
            "target": np.arange(40) * 2,
            "z": np.arange(40) * 3,
        })
        result = self.analyze(
            df,
            {"x": "numerical", "target": "target", "z": "numerical"},
        )
        self.assertEqual(result["excluded_columns"]["target"], ["target"])
        self.assertEqual(result["summary"]["total_pairs"], 1)

    def test_constant_feature_pair_is_skipped(self):
        df = pd.DataFrame({"x": [1.0] * 30, "z": np.arange(30)})
        result = self.analyze(df, {"x": "numerical", "z": "numerical"})
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_missing_values_use_pairwise_observations(self):
        df = pd.DataFrame({
            "x": [np.nan] * 5 + list(range(30)),
            "z": list(range(35)),
        })
        result = self.analyze(df, {"x": "numerical", "z": "numerical"})
        self.assertEqual(result["pairs"][0]["sample_size"], 30)

    def test_insufficient_pair_samples_are_skipped(self):
        df = pd.DataFrame({"x": [1, 2, 3], "z": [3, 2, 1]})
        result = self.analyze(
            df,
            {"x": "numerical", "z": "numerical"},
            min_samples=5,
        )
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_high_cardinality_categorical_pair_is_skipped(self):
        df = pd.DataFrame({
            "a": [f"a{i}" for i in range(30)],
            "b": [f"b{i}" for i in range(30)],
        })
        result = self.analyze(
            df,
            {"a": "categorical", "b": "categorical"},
            max_categories=5,
        )
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_vif_detects_perfect_linear_redundancy(self):
        x = np.arange(50, dtype=float)
        df = pd.DataFrame({"x": x, "duplicate": 2 * x + 5})
        result = self.analyze(
            df, {"x": "numerical", "duplicate": "numerical"}
        )
        self.assertEqual(result["vif"]["status"], "ANALYZED")
        self.assertTrue(all(item["high_vif"] for item in result["vif"]["results"]))

    def test_vif_detects_high_multicollinearity(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=200)
        z = x * 0.99 + rng.normal(0, 0.01, size=200)
        q = rng.normal(size=200)
        df = pd.DataFrame({"x": x, "z": z, "q": q})
        result = self.analyze(
            df, {"x": "numerical", "z": "numerical", "q": "numerical"}
        )
        self.assertTrue(any(item["high_vif"] for item in result["vif"]["results"]))

    def test_vif_does_not_flag_independent_features(self):
        rng = np.random.default_rng(2026)
        df = pd.DataFrame({
            "a": rng.normal(size=500),
            "b": rng.normal(size=500),
            "c": rng.normal(size=500),
        })
        result = self.analyze(
            df, {"a": "numerical", "b": "numerical", "c": "numerical"}
        )
        self.assertTrue(
            all(item["vif"] < 5 for item in result["vif"]["results"])
        )

    def test_vif_skips_single_numeric_feature(self):
        df = pd.DataFrame({"x": np.arange(30)})
        result = self.analyze(df, {"x": "numerical"})
        self.assertEqual(result["vif"]["status"], "SKIPPED")

    def test_vif_uses_complete_cases(self):
        df = pd.DataFrame({
            "x": np.arange(50, dtype=float),
            "z": np.arange(50, dtype=float) * 2,
        })
        df.loc[:9, "z"] = np.nan
        result = self.analyze(
            df, {"x": "numerical", "z": "numerical"}
        )
        self.assertEqual(result["vif"]["sample_size"], 40)

    def test_vif_skips_insufficient_complete_cases(self):
        df = pd.DataFrame({
            "a": [1, 2, 3, 4],
            "b": [2, 4, 1, 3],
            "c": [4, 1, 3, 2],
        })
        result = self.analyze(
            df,
            {"a": "numerical", "b": "numerical", "c": "numerical"},
            min_samples=3,
        )
        self.assertEqual(result["vif"]["status"], "SKIPPED")

    def test_result_is_json_serializable(self):
        result = self.analyze(
            self.numeric_data(),
            {"x": "numerical", "z": "numerical"},
        )
        self.assertIsInstance(json.dumps(result, allow_nan=False), str)

    def test_source_dataframe_is_not_modified(self):
        df = self.numeric_data()
        original = df.copy(deep=True)
        self.analyze(df, {"x": "numerical", "z": "numerical"})
        pd.testing.assert_frame_equal(df, original)

    def test_precomputed_schema_profile_is_supported(self):
        from src.dataset.schema_profiler import UniversalSchemaProfiler

        df = self.numeric_data()
        profile = UniversalSchemaProfiler(df).profile()
        result = FeatureRedundancyAnalyzer(
            df, schema_profile=profile
        ).analyze()
        self.assertEqual(result["summary"]["total_pairs"], 1)

    def test_mismatched_schema_profile_is_rejected(self):
        from src.dataset.schema_profiler import UniversalSchemaProfiler

        df = self.numeric_data()
        profile = UniversalSchemaProfiler(df).profile()
        other = pd.DataFrame({"x": [1, 2, 3], "other": [4, 5, 6]})
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(other, schema_profile=profile)

    def test_duplicate_dataframe_columns_are_rejected(self):
        df = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(df)

    def test_invalid_correlation_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(
                self.numeric_data(), correlation_threshold=1.5
            )

    def test_invalid_association_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(
                self.numeric_data(), association_threshold=-0.1
            )

    def test_invalid_vif_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(
                self.numeric_data(), vif_threshold=1.0
            )

    def test_invalid_min_samples_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(
                self.numeric_data(), min_samples=2
            )

    def test_invalid_max_categories_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureRedundancyAnalyzer(
                self.numeric_data(), max_categories=1
            )

    def test_only_unsupported_features_produce_empty_pair_list(self):
        df = pd.DataFrame({
            "text_a": ["description " + str(i) for i in range(20)],
            "text_b": ["other description " + str(i) for i in range(20)],
        })
        result = self.analyze(
            df, {"text_a": "text", "text_b": "text"}
        )
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")
        self.assertEqual(result["summary"]["analyzed_pairs"], 0)


if __name__ == "__main__":
    unittest.main()