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

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "classification"
        )

    def test_regression_detection(self):
        df = self.df.copy()
        df["price"] = [100.5, 200.5, 300.5, 400.5, 500.5, 600.5]

        result = MLReadinessEngine(df).analyze(target="price")

        self.assertEqual(
            result["target_analysis"]["task_type"],
            "regression"
        )

    def test_validation_recommendation(self):
        result = self.engine.analyze(target="quality")

        self.assertEqual(
            result["validation_recommendation"]["strategy"],
            "stratified_k_fold"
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


if __name__ == "__main__":
    unittest.main()
