import json
import unittest

import numpy as np
import pandas as pd

from src.features.interaction import FeatureInteractionAnalyzer


class TestFeatureInteractionAnalyzer(unittest.TestCase):

    @staticmethod
    def regression_interaction_data(seed=42, n=500):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        y = 1.5 * x - 0.8 * z + 3.0 * x * z
        y += rng.normal(0, 0.5, size=n)
        return pd.DataFrame({"x": x, "z": z, "target": y})

    @staticmethod
    def classification_interaction_data(seed=123, n=700):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        linear = 1.4 * x + 1.2 * z + 2.5 * x * z
        probability = 1 / (1 + np.exp(-linear))
        y = rng.binomial(1, probability)
        return pd.DataFrame({"x": x, "z": z, "target": y})

    @staticmethod
    def analyzer(df, roles, task="regression", **kwargs):
        options = {"min_samples": 30}
        options.update(kwargs)

        return FeatureInteractionAnalyzer(
            df,
            target_column="target",
            task_type=task,
            declared_roles=roles,
            **options,
        )

    def test_numeric_regression_detects_interaction(self):
        df = self.regression_interaction_data()
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        pair = result["pairs"][0]
        self.assertEqual(pair["status"], "ANALYZED")
        self.assertLess(pair["test"]["p_value"], 0.05)

    def test_numeric_regression_reports_partial_r_squared(self):
        df = self.regression_interaction_data()
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        self.assertIn("partial_r_squared", result["pairs"][0]["test"]["effect_size_name"])

    def test_numeric_regression_has_nested_model_degrees_of_freedom(self):
        df = self.regression_interaction_data()
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        dof = result["pairs"][0]["test"]["degrees_of_freedom"]
        self.assertEqual(dof["numerator"], 1)
        self.assertGreater(dof["denominator"], 0)

    def test_numeric_classification_detects_binary_interaction(self):
        df = self.classification_interaction_data()
        result = self.analyzer(
            df,
            {"x": "numerical", "z": "numerical"},
            task="classification",
        ).analyze()
        pair = result["pairs"][0]
        self.assertEqual(pair["status"], "ANALYZED")
        self.assertLess(pair["test"]["p_value"], 0.05)

    def test_classification_reports_likelihood_ratio(self):
        df = self.classification_interaction_data()
        result = self.analyzer(
            df,
            {"x": "numerical", "z": "numerical"},
            task="classification",
        ).analyze()
        self.assertEqual(
            result["pairs"][0]["test"]["statistic_name"],
            "likelihood_ratio_chi_square",
        )

    def test_multiclass_classification_is_supported(self):
        rng = np.random.default_rng(11)
        n = 600
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        score = x * z + 0.5 * x - 0.3 * z
        labels = np.where(score > 0.5, "high", np.where(score < -0.5, "low", "mid"))
        df = pd.DataFrame({"x": x, "z": z, "target": labels})
        result = self.analyzer(
            df,
            {"x": "numerical", "z": "numerical"},
            task="classification",
        ).analyze()
        self.assertEqual(result["target_summary"]["class_count"], 3)
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_categorical_numeric_regression_interaction(self):
        rng = np.random.default_rng(13)
        n = 600
        x = rng.normal(size=n)
        group = rng.choice(["A", "B", "C"], size=n)
        effect = np.select(
            [group == "A", group == "B", group == "C"],
            [0.0, 1.0, -1.0],
        )
        y = 2 * x + effect * x + rng.normal(0, 0.3, n)
        df = pd.DataFrame({"x": x, "group": group, "target": y})
        result = self.analyzer(
            df,
            {"x": "numerical", "group": "categorical"},
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")
        self.assertLess(result["pairs"][0]["test"]["p_value"], 0.05)
        self.assertEqual(result["pairs"][0]["interaction_term_count"], 2)

    def test_categorical_categorical_regression_interaction(self):
        rng = np.random.default_rng(27)
        n = 600
        a = rng.choice(["A", "B", "C"], size=n)
        b = rng.choice(["X", "Y"], size=n)
        interaction = np.where(
            (a == "B") & (b == "Y"), 4.0,
            np.where((a == "C") & (b == "Y"), -3.0, 0.0),
        )
        y = interaction + rng.normal(0, 0.5, n)
        df = pd.DataFrame({"a": a, "b": b, "target": y})
        result = self.analyzer(
            df,
            {"a": "categorical", "b": "categorical"},
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")
        self.assertLess(result["pairs"][0]["test"]["p_value"], 0.05)

    def test_categorical_categorical_classification(self):
        rng = np.random.default_rng(29)
        n = 700
        a = rng.choice(["A", "B", "C"], size=n)
        b = rng.choice(["X", "Y"], size=n)
        probability = np.where(
            (a == "B") & (b == "Y"), 0.95,
            np.where((a == "C") & (b == "Y"), 0.05, 0.5),
        )
        y = rng.binomial(1, probability)
        df = pd.DataFrame({"a": a, "b": b, "target": y})
        result = self.analyzer(
            df,
            {"a": "categorical", "b": "categorical"},
            task="classification",
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_datetime_feature_is_supported(self):
        rng = np.random.default_rng(31)
        n = 100
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        x = np.arange(n, dtype=float)
        y = x * np.sin(x / 10) + rng.normal(0, 0.2, n)
        df = pd.DataFrame({
            "date": dates,
            "x": x,
            "target": y,
        })
        result = self.analyzer(
            df, {"date": "datetime", "x": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_ordered_categorical_feature_is_supported(self):
        n = 120
        rng = np.random.default_rng(35)
        rating = pd.Categorical(
            rng.choice(["low", "medium", "high"], n),
            categories=["low", "medium", "high"],
            ordered=True,
        )
        x = rng.normal(size=n)
        rank = pd.Series(rating).cat.codes.to_numpy()
        y = rank * x + rng.normal(0, 0.3, n)
        df = pd.DataFrame({"rating": rating, "x": x, "target": y})
        result = self.analyzer(
            df, {"rating": "ordinal", "x": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_explicit_ordinal_order_is_supported(self):
        rng = np.random.default_rng(36)
        n = 120
        rating = rng.choice(["low", "medium", "high"], n)
        x = rng.normal(size=n)
        rank = pd.Series(rating).map(
            {"low": 0, "medium": 1, "high": 2}
        ).to_numpy()
        y = rank * x + rng.normal(0, 0.3, n)
        df = pd.DataFrame({"rating": rating, "x": x, "target": y})
        result = FeatureInteractionAnalyzer(
            df,
            "target",
            "regression",
            declared_roles={"rating": "ordinal", "x": "numerical"},
            ordinal_orders={"rating": ["low", "medium", "high"]},
            min_samples=30,
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")

    def test_unordered_ordinal_is_treated_as_categorical(self):
        rng = np.random.default_rng(37)
        n = 120
        rating = rng.choice(["low", "medium", "high"], n)
        x = rng.normal(size=n)
        y = x * np.where(rating == "high", 2, 0.5) + rng.normal(0, 0.2, n)
        df = pd.DataFrame({"rating": rating, "x": x, "target": y})
        result = self.analyzer(
            df, {"rating": "ordinal", "x": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "ANALYZED")
        self.assertTrue(
            any("No ordinal order supplied" in warning
                for warning in result["pairs"][0]["warnings"])
        )

    def test_text_feature_is_skipped(self):
        df = pd.DataFrame({
            "description": ["long description " + str(i) for i in range(80)],
            "x": np.arange(80, dtype=float),
            "target": np.arange(80, dtype=float),
        })
        result = self.analyzer(
            df, {"description": "text", "x": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_unknown_feature_is_skipped(self):
        df = pd.DataFrame({
            "unknown": [f"code_{i}" for i in range(80)],
            "x": np.arange(80, dtype=float),
            "target": np.arange(80, dtype=float),
        })
        result = self.analyzer(
            df, {"unknown": "unknown", "x": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_identifier_and_target_are_excluded(self):
        df = self.regression_interaction_data()
        df["record_id"] = np.arange(len(df))
        result = self.analyzer(
            df,
            {
                "x": "numerical",
                "z": "numerical",
                "record_id": "identifier",
            },
        ).analyze()
        self.assertEqual(result["excluded_columns"]["identifier"], ["record_id"])
        self.assertEqual(result["excluded_columns"]["target"], ["target"])
        self.assertEqual(result["dataset"]["feature_count"], 3)

    def test_missing_values_use_pairwise_complete_rows(self):
        df = self.regression_interaction_data()
        df.loc[:9, "x"] = np.nan
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["sample_size"], len(df) - 10)

    def test_insufficient_pair_samples_are_skipped(self):
        df = self.regression_interaction_data(n=60)
        df.loc[0:40, "x"] = np.nan
        result = self.analyzer(
            df,
            {"x": "numerical", "z": "numerical"},
            min_samples=30,
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_constant_feature_is_skipped(self):
        df = pd.DataFrame({
            "x": np.ones(100),
            "z": np.arange(100, dtype=float),
            "target": np.arange(100, dtype=float),
        })
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_high_cardinality_categorical_is_skipped(self):
        n = 100
        df = pd.DataFrame({
            "category": [f"city_{i}" for i in range(n)],
            "x": np.arange(n, dtype=float),
            "target": np.arange(n, dtype=float) ** 2,
        })
        result = self.analyzer(
            df,
            {"category": "categorical", "x": "numerical"},
            max_categories=10,
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_interaction_term_limit_is_enforced(self):
        n = 120
        rng = np.random.default_rng(42)
        a = rng.choice(["a", "b", "c", "d"], n)
        b = rng.choice(["w", "x", "y", "z"], n)
        df = pd.DataFrame({
            "a": a,
            "b": b,
            "target": rng.normal(size=n),
        })
        result = self.analyzer(
            df,
            {"a": "categorical", "b": "categorical"},
            max_interaction_terms=2,
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")
        self.assertEqual(
            result["pairs"][0]["skip_reason"],
            "interaction_term_limit_exceeded",
        )

    def test_design_column_limit_is_enforced(self):
        n = 120
        rng = np.random.default_rng(44)
        a = rng.choice(["a", "b", "c"], n)
        b = rng.choice(["w", "x", "y"], n)
        df = pd.DataFrame({
            "a": a,
            "b": b,
            "target": rng.normal(size=n),
        })
        result = self.analyzer(
            df,
            {"a": "categorical", "b": "categorical"},
            max_design_columns=3,
        ).analyze()
        self.assertEqual(result["pairs"][0]["status"], "SKIPPED")

    def test_max_pairs_limit_is_reported(self):
        rng = np.random.default_rng(45)
        n = 120
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "d": rng.normal(size=n),
            "target": rng.normal(size=n),
        })
        result = self.analyzer(
            df,
            {
                "a": "numerical",
                "b": "numerical",
                "c": "numerical",
                "d": "numerical",
            },
            max_pairs=2,
        ).analyze()
        self.assertEqual(result["dataset"]["candidate_pairs"], 6)
        self.assertEqual(result["dataset"]["evaluated_pairs"], 2)
        self.assertEqual(result["dataset"]["untested_pairs_due_to_limit"], 4)

    def test_fdr_adjustment_is_reported(self):
        df = self.regression_interaction_data()
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        pair = result["pairs"][0]
        self.assertIsNotNone(pair["p_value_adjusted"])
        self.assertIsInstance(pair["significant_after_fdr"], bool)

    def test_result_is_json_serializable(self):
        df = self.regression_interaction_data()
        result = self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        self.assertIsInstance(json.dumps(result, allow_nan=False), str)

    def test_source_dataframe_is_not_modified(self):
        df = self.regression_interaction_data()
        original = df.copy(deep=True)
        self.analyzer(
            df, {"x": "numerical", "z": "numerical"}
        ).analyze()
        pd.testing.assert_frame_equal(df, original)

    def test_precomputed_schema_profile_is_supported(self):
        from src.dataset.schema_profiler import UniversalSchemaProfiler

        df = self.regression_interaction_data()
        profile = UniversalSchemaProfiler(df).profile(
            target_column="target"
        )
        result = FeatureInteractionAnalyzer(
            df,
            "target",
            "regression",
            schema_profile=profile,
            min_samples=30,
        ).analyze()
        self.assertEqual(result["summary"]["total_evaluated_pairs"], 1)

    def test_invalid_task_type_is_rejected(self):
        df = self.regression_interaction_data()
        with self.assertRaises(ValueError):
            FeatureInteractionAnalyzer(
                df,
                "target",
                "clustering",
                min_samples=30,
            )

    def test_non_numeric_regression_target_is_rejected(self):
        df = pd.DataFrame({
            "x": np.arange(50),
            "z": np.arange(50) * 2,
            "target": ["bad"] * 50,
        })
        with self.assertRaises(ValueError):
            self.analyzer(
                df, {"x": "numerical", "z": "numerical"}
            ).analyze()

    def test_single_class_target_is_rejected(self):
        df = pd.DataFrame({
            "x": np.arange(50),
            "z": np.arange(50) * 2,
            "target": ["only"] * 50,
        })
        with self.assertRaises(ValueError):
            self.analyzer(
                df,
                {"x": "numerical", "z": "numerical"},
                task="classification",
            ).analyze()

    def test_invalid_alpha_is_rejected(self):
        df = self.regression_interaction_data()
        with self.assertRaises(ValueError):
            FeatureInteractionAnalyzer(
                df, "target", "regression", alpha=1.0
            )

    def test_invalid_max_pairs_is_rejected(self):
        df = self.regression_interaction_data()
        with self.assertRaises(ValueError):
            FeatureInteractionAnalyzer(
                df, "target", "regression", max_pairs=0
            )

    def test_invalid_max_interaction_terms_is_rejected(self):
        df = self.regression_interaction_data()
        with self.assertRaises(ValueError):
            FeatureInteractionAnalyzer(
                df, "target", "regression", max_interaction_terms=0
            )

    def test_invalid_max_iterations_is_rejected(self):
        df = self.regression_interaction_data()
        with self.assertRaises(ValueError):
            FeatureInteractionAnalyzer(
                df, "target", "regression", max_iterations=2
            )

    def test_no_candidate_pairs_is_valid(self):
        df = pd.DataFrame({
            "x": np.arange(80, dtype=float),
            "target": np.arange(80, dtype=float) ** 2,
        })
        result = self.analyzer(
            df, {"x": "numerical"}
        ).analyze()
        self.assertEqual(result["summary"]["total_evaluated_pairs"], 0)


if __name__ == "__main__":
    unittest.main()