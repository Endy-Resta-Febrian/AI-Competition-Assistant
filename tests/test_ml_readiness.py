import unittest
import pandas as pd

from src.dataset.ml_readiness import MLReadinessEngine


class TestMLReadiness(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "alcohol": [10, 11, 12, 10, 11, 12],
            "density": [1.0, 0.9, 0.8, 1.0, 0.9, 0.8],
            "quality": [5, 6, 7, 5, 6, 7]
        })

        self.engine = MLReadinessEngine(self.df)

    def test_detect_target_candidate(self):
        result = self.engine.detect_target_candidates()
        self.assertEqual(result[0]["column"], "quality")

    def test_automatic_target_selection(self):
        result = self.engine.analyze()

        self.assertEqual(
            result["target_selection"]["column"], "quality"
        )
        self.assertEqual(
            result["target_selection"]["selection"],
            "automatic_candidate"
        )

    def test_manual_target_selection(self):
        result = self.engine.analyze(target="alcohol")

        self.assertEqual(
            result["target_selection"]["column"], "alcohol"
        )
        self.assertEqual(
            result["target_selection"]["selection"], "manual"
        )

    def test_classification_detection(self):
        result = self.engine.analyze(target="quality")

        self.assertIsNone(
            result["target_analysis"]["task_type"]
        )
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "ambiguous"
        )
    def test_regression_detection(self):
        df = self.df.copy()
        df["price"] = [100.5, 200.5, 300.5, 400.5, 500.5, 600.5]

        result = MLReadinessEngine(df).analyze(target="price")

        self.assertIsNone(result["target_analysis"]["task_type"])
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "ambiguous"
        )

    def test_validation_recommendation(self):
        result = self.engine.analyze(target="quality")

        self.assertEqual(
            result["validation_recommendation"]["strategy"],
            "manual_review"
        )
    def test_adaptive_validation_splits(self):
        expected = {
            10: (5, False),
            5: (5, True),
            4: (3, True),
            3: (3, True),
            2: (2, True),
            1: (None, True)
        }

        for minority_count, (splits, has_warning) in expected.items():
            with self.subTest(minority_count=minority_count):
                result = self.engine.recommend_validation({
                    "task_type": "classification",
                    "minority_class_count": minority_count
                })

                if splits is None:
                    self.assertEqual(
                        result["strategy"], "manual_review"
                    )
                    self.assertNotIn("suggested_splits", result)
                else:
                    self.assertEqual(
                        result["strategy"], "stratified_k_fold"
                    )
                    self.assertEqual(
                        result["suggested_splits"], splits
                    )

                self.assertEqual(
                    bool(result["warnings"]), has_warning
                )

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            self.engine.analyze(target="unknown")

    def test_readiness_score(self):
        result = self.engine.analyze(target="quality")
        score = result["readiness_assessment"]["score"]

        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)


    def test_normalized_recall_at_5_percent_analysis(self):
        df = pd.DataFrame({
            "feature": range(100),
            "label": [1] * 40 + [0] * 60
        })

        result = MLReadinessEngine(df).analyze(
            target="label",
            competition_metric="NormalizedRecall@5%",
            audit_fraction=0.05,
            positive_label=1
        )

        metric = result["competition_metric_analysis"]

        self.assertEqual(metric["metric"], "NormalizedRecall@5%")
        self.assertEqual(metric["total_rows"], 100)
        self.assertEqual(metric["audit_budget"], 5)
        self.assertEqual(metric["positive_count"], 40)
        self.assertEqual(metric["normalization_denominator"], 5)
        self.assertTrue(metric["ranking_required"])

    def test_normalized_recall_uses_configured_positive_label(self):
        df = pd.DataFrame({
            "feature": range(100),
            "label": ["fraud"] * 10 + ["legitimate"] * 90
        })

        result = MLReadinessEngine(df).analyze(
            target="label",
            competition_metric="NormalizedRecall@5%",
            audit_fraction=0.05,
            positive_label="fraud"
        )

        metric = result["competition_metric_analysis"]

        self.assertEqual(metric["positive_label"], "fraud")
        self.assertEqual(metric["positive_count"], 10)
        self.assertEqual(metric["normalization_denominator"], 5)

    def test_normalized_recall_rejects_invalid_audit_fraction(self):
        with self.assertRaises(ValueError):
            self.engine.analyze(
                target="quality",
                competition_metric="NormalizedRecall@5%",
                audit_fraction=0
            )

    def test_normalized_recall_rejects_non_binary_target(self):
        df = pd.DataFrame({
            "feature": range(6),
            "label": [0, 1, 2, 0, 1, 2]
        })

        with self.assertRaises(ValueError):
            MLReadinessEngine(df).analyze(
                target="label",
                competition_metric="NormalizedRecall@5%"
            )



    def test_numeric_binary_target_is_ambiguous(self):
        df = pd.DataFrame({
            "feature": range(100),
            "label": [0.0, 1.0] * 50
        })

        result = MLReadinessEngine(df).analyze(target="label")

        self.assertEqual(
            result["target_analysis"]["task_type"],
            None
        )
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "ambiguous"
        )

    def test_numeric_ordinal_target_is_ambiguous(self):
        df = pd.DataFrame({
            "feature": range(100),
            "rating": [1, 2, 3, 4, 5] * 20
        })

        result = MLReadinessEngine(df).analyze(target="rating")

        self.assertIsNone(result["target_analysis"]["task_type"])
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "ambiguous"
        )

    def test_numeric_continuous_target_detects_regression(self):
        df = pd.DataFrame({
            "feature": range(100),
            "value": [i + 0.123 for i in range(100)]
        })

        result = MLReadinessEngine(df).analyze(target="value")

        self.assertIsNone(result["target_analysis"]["task_type"])
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "ambiguous"
        )

    def test_explicit_regression_detection(self):
        df = pd.DataFrame({
            "feature": range(100),
            "value": [i + 0.123 for i in range(100)]
        })

        result = MLReadinessEngine(df).analyze(
            target="value",
            task_type="regression"
        )

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "regression"
        )
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "confirmed"
        )
        self.assertEqual(
            result["validation_recommendation"]["strategy"],
            "k_fold"
        )

    def test_low_cardinality_features_are_not_target_candidates(self):
        df = pd.DataFrame({
            "feature_a": [0, 1] * 10,
            "feature_b": [1, 2, 3, 4, 5] * 4,
            "record_id": range(20)
        })

        candidates = MLReadinessEngine(df).detect_target_candidates()

        self.assertEqual(candidates, [])

    def test_regression_readiness_score_excludes_class_balance(self):
        df = pd.DataFrame({
            "feature": range(120),
            "price": [float(i) * 1.5 for i in range(120)]
        })

        result = MLReadinessEngine(df).analyze(
            target="price",
            task_type="regression"
        )

        readiness = result["readiness_assessment"]

        self.assertEqual(readiness["score"], 100.0)
        self.assertNotIn("class_balance", readiness["checks"])

    def test_boolean_target_detects_classification(self):
        df = pd.DataFrame({
            "feature": range(10),
            "outcome": [True, False] * 5
        })

        result = MLReadinessEngine(df).analyze(target="outcome")

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "classification"
        )

    def test_text_target_detects_classification(self):
        df = pd.DataFrame({
            "feature": range(6),
            "category": ["A", "B", "C", "A", "B", "C"]
        })

        result = MLReadinessEngine(df).analyze(target="category")

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "classification"
        )

    def test_constant_target_is_rejected(self):
        df = pd.DataFrame({
            "feature": range(5),
            "target": [1, 1, 1, 1, 1]
        })

        with self.assertRaises(ValueError):
            MLReadinessEngine(df).analyze(target="target")

    def test_equal_target_candidates_are_not_selected_automatically(self):
        df = pd.DataFrame({
            "label": [0, 1, 0, 1, 0, 1],
            "target": [1, 0, 1, 0, 1, 0],
            "feature": range(6)
        })

        result = MLReadinessEngine(df).analyze()

        self.assertIsNone(result["target_selection"]["column"])
        self.assertEqual(
            result["target_selection"]["selection"],
            "ambiguous"
        )

    def test_explicit_task_type_resolves_numeric_binary_ambiguity(self):
        df = pd.DataFrame({
            "feature": range(20),
            "label": [0.0, 1.0] * 10
        })

        result = MLReadinessEngine(df).analyze(
            target="label",
            task_type="classification"
        )

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "classification"
        )
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "confirmed"
        )
        self.assertEqual(
            result["validation_recommendation"]["strategy"],
            "stratified_k_fold"
        )

    def test_ambiguous_task_does_not_pass_readiness_target_check(self):
        df = pd.DataFrame({
            "feature": range(20),
            "label": [0.0, 1.0] * 10
        })

        result = MLReadinessEngine(df).analyze(target="label")

        self.assertFalse(
            result["readiness_assessment"]["checks"]["target"]["passed"]
        )

    def test_invalid_explicit_task_type_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.analyze(
                target="quality",
                task_type="clustering"
            )


    def test_object_numeric_target_remains_ambiguous(self):
        df = pd.DataFrame({
            "feature": range(6),
            "value": pd.Series(
                [10, 20.5, 30, 40.5, 50, 60.5],
                dtype=object,
            ),
        })

        result = MLReadinessEngine(df).analyze(target="value")

        self.assertIsNone(result["target_analysis"]["task_type"])
        self.assertEqual(
            result["target_analysis"]["task_status"],
            "ambiguous",
        )

    def test_binary_classification_reports_task_variant(self):
        df = pd.DataFrame({
            "feature": range(8),
            "outcome": ["yes", "no"] * 4,
        })

        result = MLReadinessEngine(df).analyze(target="outcome")

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "classification",
        )
        self.assertEqual(
            result["target_analysis"]["task_variant"],
            "binary",
        )

    def test_multiclass_classification_reports_task_variant(self):
        df = pd.DataFrame({
            "feature": range(9),
            "category": ["A", "B", "C"] * 3,
        })

        result = MLReadinessEngine(df).analyze(target="category")

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "classification",
        )
        self.assertEqual(
            result["target_analysis"]["task_variant"],
            "multiclass",
        )

    def test_ml_readiness_includes_universal_schema_profile(self):
        result = self.engine.analyze(target="quality")

        self.assertIn("schema_profile", result)

        columns = {
            item["column"]: item
            for item in result["schema_profile"]["columns"]
        }

        self.assertEqual(
            columns["quality"]["semantic_role"],
            "target",
        )
        self.assertEqual(
            result["schema_profile"]["shape"],
            {"rows": 6, "columns": 3},
        )


if __name__ == "__main__":
    unittest.main()
