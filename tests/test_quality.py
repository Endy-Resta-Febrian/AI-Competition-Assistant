import unittest
import pandas as pd

from src.dataset.quality import DataQualityChecker


class TestDataQuality(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "feature": [1, 2, 2, 100, None],
            "category": ["A", "B", "B", "A", "A"],
            "constant": [1, 1, 1, 1, 1],
            "quality": [5, 6, 6, 7, 5]
        })

        self.checker = DataQualityChecker(self.df)

    def test_missing_values(self):
        result = self.checker.check_missing()
        self.assertEqual(result["feature"]["count"], 1)

    def test_duplicates(self):
        result = self.checker.check_duplicates()
        self.assertEqual(result["duplicate_rows"], 1)

    def test_constant_columns(self):
        result = self.checker.check_constant_columns()
        self.assertIn("constant", result)

    def test_outlier_detection(self):
        result = self.checker.check_outliers()
        self.assertIn("feature", result)
        self.assertGreater(result["feature"]["outlier_count"], 0)

    def test_leakage_name_check(self):
        df = self.df.copy()
        df["predicted_quality"] = [5, 6, 6, 7, 5]

        checker = DataQualityChecker(df)
        result = checker.check_potential_leakage("quality")

        self.assertTrue(
            any(x["column"] == "predicted_quality" for x in result)
        )

    def test_percentage_is_python_float(self):
        result = self.checker.check_duplicates()
        self.assertIsInstance(result["percentage"], float)


    def test_train_test_ids_without_overlap(self):
        train = pd.DataFrame({"claim_id": ["A", "B", "C"]})
        test = pd.DataFrame({"claim_id": ["D", "E"]})

        result = DataQualityChecker(train).check_train_test_id_overlap(
            test, "claim_id"
        )

        self.assertEqual(result["overlap_count"], 0)
        self.assertFalse(result["has_overlap"])

    def test_train_test_ids_with_overlap(self):
        train = pd.DataFrame({"claim_id": ["A", "B", "C"]})
        test = pd.DataFrame({"claim_id": ["C", "D"]})

        result = DataQualityChecker(train).check_train_test_id_overlap(
            test, "claim_id"
        )

        self.assertEqual(result["overlap_count"], 1)
        self.assertTrue(result["has_overlap"])

    def test_train_test_ids_with_missing_values(self):
        train = pd.DataFrame({"claim_id": ["A", None, "C"]})
        test = pd.DataFrame({"claim_id": ["D", None]})

        result = DataQualityChecker(train).check_train_test_id_overlap(
            test, "claim_id"
        )

        self.assertEqual(result["train_missing_ids"], 1)
        self.assertEqual(result["test_missing_ids"], 1)
        self.assertEqual(result["overlap_count"], 0)

    def test_train_test_id_missing_column(self):
        train = pd.DataFrame({"claim_id": ["A", "B"]})
        test = pd.DataFrame({"other_id": ["C"]})

        with self.assertRaises(ValueError):
            DataQualityChecker(train).check_train_test_id_overlap(
                test, "claim_id"
            )


    def test_analyze_with_train_test_overlap(self):
        train = pd.DataFrame({"claim_id": ["A", "B", "C"]})
        test = pd.DataFrame({"claim_id": ["C", "D"]})

        result = DataQualityChecker(train).analyze(
            test_dataframe=test,
            id_column="claim_id"
        )

        self.assertEqual(
            result["train_test_id_overlap"]["overlap_count"], 1
        )
        self.assertTrue(
            result["train_test_id_overlap"]["has_overlap"]
        )

    def test_analyze_without_test_dataframe_preserves_old_behavior(self):
        result = self.checker.analyze(target="quality")

        self.assertIn("missing_values", result)
        self.assertIn("potential_leakage", result)
        self.assertNotIn("train_test_id_overlap", result)

    def test_analyze_rejects_incomplete_overlap_arguments(self):
        test = pd.DataFrame({"claim_id": ["A"]})

        with self.assertRaises(ValueError):
            self.checker.analyze(test_dataframe=test)


    def test_outlier_check_can_exclude_target(self):
        result = self.checker.check_outliers(
            exclude_columns=["quality"]
        )

        self.assertIn("feature", result)
        self.assertNotIn("quality", result)

    def test_outlier_check_rejects_unknown_excluded_columns(self):
        with self.assertRaises(ValueError):
            self.checker.check_outliers(
                exclude_columns=["missing_column"]
            )

    def test_analyze_separates_feature_and_target_outliers(self):
        result = self.checker.analyze(target="quality")

        self.assertIn("outliers", result)
        self.assertIn("feature_outliers", result)
        self.assertIn("target_outliers", result)

        self.assertNotIn(
            "quality",
            result["feature_outliers"],
        )

        self.assertEqual(
            result["target_outliers"].get("quality"),
            result["outliers"].get("quality"),
        )


if __name__ == "__main__":
    unittest.main()
