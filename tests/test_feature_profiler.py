import unittest

import numpy as np
import pandas as pd

from src.features.profiler import FeatureProfiler


class TestFeatureProfiler(unittest.TestCase):
    def test_profiles_numerical_statistics(self):
        df = pd.DataFrame({"age": [10, 20, 30, 40]})
        result = FeatureProfiler(df).analyze()
        feature = result["features"][0]
        stats = feature["statistics"]

        self.assertEqual(feature["semantic_role"], "numerical")
        self.assertEqual(stats["valid_count"], 4)
        self.assertEqual(stats["mean"], 25.0)
        self.assertEqual(stats["median"], 25.0)
        self.assertEqual(stats["minimum"], 10.0)
        self.assertEqual(stats["maximum"], 40.0)
        self.assertEqual(stats["zero_count"], 0)

    def test_numerical_profile_handles_missing_invalid_and_infinite_values(self):
        df = pd.DataFrame({"amount": [1.0, 2.0, np.nan, np.inf, -np.inf]})
        result = FeatureProfiler(df).analyze()
        stats = result["features"][0]["statistics"]

        self.assertEqual(stats["valid_count"], 2)
        self.assertEqual(stats["non_finite_count"], 2)
        self.assertEqual(stats["invalid_count"], 0)

    def test_numerical_profile_reports_non_numeric_conversion_failures(self):
        df = pd.DataFrame({"amount": pd.Series([1, 2, "bad", 4], dtype=object)})
        schema = {
            "schema_version": "1.0",
            "columns": [{
                "column": "amount", "physical_type": "mixed",
                "semantic_role": "numerical", "confidence": 1.0,
                "row_count": 4, "non_null_count": 4, "missing_count": 0,
                "missing_ratio": 0.0, "unique_count": 4, "unique_ratio": 1.0,
                "warnings": [],
            }],
        }
        stats = FeatureProfiler(df, schema_profile=schema).analyze()["features"][0]["statistics"]
        self.assertEqual(stats["invalid_count"], 1)
        self.assertEqual(stats["valid_count"], 3)

    def test_profiles_categorical_frequencies(self):
        df = pd.DataFrame({"city": ["A", "A", "B", "C", "A"]})
        result = FeatureProfiler(df, top_n=2).analyze()
        feature = result["features"][0]
        stats = feature["statistics"]

        self.assertEqual(feature["semantic_role"], "categorical")
        self.assertEqual(stats["category_count"], 3)
        self.assertEqual(stats["top_categories"][0]["value"], "A")
        self.assertEqual(stats["top_categories"][0]["count"], 3)
        self.assertEqual(len(stats["top_categories"]), 2)
        self.assertAlmostEqual(stats["dominance_ratio"], 0.6)

    def test_profiles_ordinal_with_declared_category_order(self):
        df = pd.DataFrame({
            "rating": pd.Categorical(
                ["medium", "low", "high", "medium"],
                categories=["low", "medium", "high"],
                ordered=True,
            )
        })
        feature = FeatureProfiler(df).analyze()["features"][0]

        self.assertEqual(feature["semantic_role"], "ordinal")
        self.assertEqual(
            feature["statistics"]["ordered_levels"],
            ["low", "medium", "high"],
        )

    def test_profiles_explicit_numeric_categorical_role(self):
        df = pd.DataFrame({"region_code": [1, 2, 1, 3]})
        feature = FeatureProfiler(
            df, declared_roles={"region_code": "categorical"}
        ).analyze()["features"][0]

        self.assertEqual(feature["semantic_role"], "categorical")
        self.assertEqual(feature["statistics"]["category_count"], 3)

    def test_profiles_datetime_dtype(self):
        df = pd.DataFrame({
            "created_at": pd.to_datetime(["2025-01-01", "2025-01-03", None])
        })
        feature = FeatureProfiler(df).analyze()["features"][0]

        self.assertEqual(feature["semantic_role"], "datetime")
        self.assertEqual(feature["statistics"]["valid_count"], 2)
        self.assertAlmostEqual(feature["statistics"]["span_days"], 2.0)

    def test_profiles_datetime_strings(self):
        df = pd.DataFrame({
            "created_at": ["2025-01-01", "2025-01-02", "2025-01-03"]
        })
        feature = FeatureProfiler(df).analyze()["features"][0]
        self.assertEqual(feature["semantic_role"], "datetime")
        self.assertEqual(feature["statistics"]["valid_count"], 3)

    def test_profiles_text_length_without_exposing_text_samples(self):
        df = pd.DataFrame({
            "description": [
                "A sufficiently long description for the first record.",
                "A sufficiently long description for the second record.",
            ]
        })
        feature = FeatureProfiler(df).analyze()["features"][0]

        self.assertEqual(feature["semantic_role"], "text")
        self.assertEqual(feature["statistics"]["valid_count"], 2)
        self.assertGreater(feature["statistics"]["mean_character_length"], 30)
        self.assertNotIn("samples", feature["statistics"])

    def test_unknown_role_gets_limited_profile(self):
        df = pd.DataFrame({"opaque_code": range(30)})
        feature = FeatureProfiler(df).analyze()["features"][0]

        self.assertEqual(feature["semantic_role"], "unknown")
        self.assertEqual(feature["statistics"]["analysis_status"], "limited")
        self.assertTrue(feature["warnings"])

    def test_excludes_target_and_identifier_from_features(self):
        df = pd.DataFrame({
            "record_id": [1, 2, 3, 4],
            "age": [20, 30, 40, 50],
            "target": [0, 1, 0, 1],
        })
        result = FeatureProfiler(df, target_column="target").analyze()

        self.assertEqual([item["column"] for item in result["features"]], ["age"])
        self.assertEqual(result["excluded_columns"]["identifier"], ["record_id"])
        self.assertEqual(result["excluded_columns"]["target"], ["target"])

    def test_accepts_precomputed_schema_profile(self):
        df = pd.DataFrame({"age": [20, 30, 40]})
        schema = UniversalSchemaForTest.profile(df)
        result = FeatureProfiler(df, schema_profile=schema).analyze()
        self.assertEqual(result["features"][0]["column"], "age")

    def test_rejects_schema_profile_with_missing_column(self):
        df = pd.DataFrame({"age": [20, 30]})
        schema = {"columns": []}
        with self.assertRaises(ValueError):
            FeatureProfiler(df, schema_profile=schema)

    def test_rejects_target_mismatch_in_precomputed_schema(self):
        df = pd.DataFrame({"age": [20, 30], "target": [0, 1]})
        schema = UniversalSchemaForTest.profile(df)
        with self.assertRaises(ValueError):
            FeatureProfiler(
                df, schema_profile=schema, target_column="target"
            )

    def test_rejects_invalid_top_n(self):
        df = pd.DataFrame({"age": [20, 30]})
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    FeatureProfiler(df, top_n=value)

    def test_rejects_non_dataframe_input(self):
        with self.assertRaises(TypeError):
            FeatureProfiler([1, 2, 3])

    def test_rejects_empty_dataframe(self):
        with self.assertRaises(ValueError):
            FeatureProfiler(pd.DataFrame())

    def test_does_not_modify_source_dataframe(self):
        df = pd.DataFrame({
            "age": [20, 30, 40],
            "city": ["A", "B", "A"],
        })
        before = df.copy(deep=True)
        FeatureProfiler(df).analyze()
        pd.testing.assert_frame_equal(df, before)

    def test_output_contains_role_counts_and_metadata(self):
        df = pd.DataFrame({
            "age": [20, 30, 40],
            "city": ["A", "B", "A"],
        })
        result = FeatureProfiler(df).analyze()

        self.assertEqual(result["analysis_type"], "tabular_feature_profile")
        self.assertEqual(result["dataset"]["feature_count"], 2)
        self.assertEqual(result["role_counts"]["numerical"], 1)
        self.assertEqual(result["role_counts"]["categorical"], 1)


class UniversalSchemaForTest:
    @staticmethod
    def profile(dataframe):
        from src.dataset.schema_profiler import UniversalSchemaProfiler
        return UniversalSchemaProfiler(dataframe).profile()


if __name__ == "__main__":
    unittest.main()